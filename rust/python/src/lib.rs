//! PyO3 bindings for lisaba-digression-rust.
//!
//! Exposes the Rust digression detection to Python.
//!
//! **One runtime, and no GIL while Rust works.** Every detector object used to
//! build its own multi-threaded Tokio runtime — a worker thread per CPU core,
//! per object — and blocked on it holding the GIL, so no other Python thread
//! ran during a detection. The module now owns one small runtime, and each
//! call releases the GIL while Rust works. A Python LLM callable takes the GIL
//! back for the call itself and nothing more.

// PyO3 macros generate conversions that trigger this lint; suppress it crate-wide.
#![allow(clippy::useless_conversion)]

use lisaba_digression_core::{
    CallCancellation, DetectionMethod, DetectionResult, DetectionStrategy,
    DigressionDetector as CoreDetector, DigressionError as CoreError, DigressionLevel,
    DomainCategory, FastPathDetector, InputLimits, LlmService, PromptLimits, RateLimitConfig,
    SlowPathDetector, TopicDriftDetector, DEFAULT_LLM_TIMEOUT,
};
use pyo3::create_exception;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tokio::runtime::Runtime;
use tokio::sync::Semaphore;

create_exception!(
    lisaba_digression,
    DigressionError,
    PyRuntimeError,
    "A detection could not be completed."
);
create_exception!(
    lisaba_digression,
    LlmProviderError,
    DigressionError,
    "The configured LLM provider failed on its last attempt."
);
create_exception!(
    lisaba_digression,
    LlmTimeoutError,
    LlmProviderError,
    "The configured LLM provider did not answer within `llm_timeout_seconds` on its last attempt."
);

/// Worker threads in the module's runtime. Detection runs on the calling
/// thread; the workers only drive timers and wake-ups.
const RUNTIME_WORKERS: usize = 2;
/// Python LLM callables that may be running at once, across every detector.
/// They take the GIL in turn, so more threads would only queue on it.
const MAX_PROVIDER_THREADS: usize = 64;

static RUNTIME: OnceLock<Result<Runtime, String>> = OnceLock::new();

/// One slot per running Python callable, as many as the runtime has blocking
/// threads. A call takes a slot BEFORE it is handed to `spawn_blocking` and
/// gives it back when the callable returns — which, after a timeout, is later
/// than when its caller gave up. So a call that finds no slot is refused on
/// the spot, and Tokio's blocking queue never holds more work than it has
/// threads for.
fn provider_slots() -> &'static Arc<Semaphore> {
    static SLOTS: OnceLock<Arc<Semaphore>> = OnceLock::new();
    SLOTS.get_or_init(|| Arc::new(Semaphore::new(MAX_PROVIDER_THREADS)))
}

/// Calls refused for want of a slot, since the module was loaded.
static REFUSED_AT_CAPACITY: AtomicU64 = AtomicU64::new(0);

/// How many LLM calls were refused because `MAX_CONCURRENT_LLM_CALLS`
/// callables were already running, since the module was loaded. Each refused
/// call counts once: a refusal is not retried.
#[pyfunction]
fn llm_calls_refused_at_capacity() -> u64 {
    REFUSED_AT_CAPACITY.load(Ordering::SeqCst)
}

/// Marks a call abandoned when its future is dropped — by a timeout.
struct AbandonOnDrop(Arc<AtomicBool>);

impl Drop for AbandonOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// The module's one runtime, built on first use.
fn runtime() -> PyResult<&'static Runtime> {
    RUNTIME
        .get_or_init(|| {
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(RUNTIME_WORKERS)
                .max_blocking_threads(MAX_PROVIDER_THREADS)
                .thread_name("lisaba-digression")
                .enable_all()
                .build()
                .map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to create tokio runtime: {e}")))
}

/// A configuration mistake is a `ValueError`; a provider failure says which.
fn to_py_err(err: CoreError) -> PyErr {
    let message = err.to_string();
    match err {
        CoreError::ConfigurationError(_) => PyValueError::new_err(message),
        CoreError::LLMTimeout(_) => LlmTimeoutError::new_err(message),
        CoreError::LLMServiceError(_)
        | CoreError::LLMInvalidResponse(_)
        | CoreError::LLMAtCapacity(_) => LlmProviderError::new_err(message),
        CoreError::DetectionFailed(_) => DigressionError::new_err(message),
    }
}

fn to_categories(categories: Vec<(String, Vec<String>, f32)>) -> PyResult<Vec<DomainCategory>> {
    categories
        .into_iter()
        .map(|(name, keywords, weight)| {
            DomainCategory::new(name, keywords, weight).map_err(to_py_err)
        })
        .collect()
}

/// A Python callable used as the slow path's LLM: `llm(prompt: str) -> str`.
struct PyLlmService {
    callable: Arc<Py<PyAny>>,
}

#[async_trait::async_trait]
impl LlmService for PyLlmService {
    /// A refusal happens before `spawn_blocking` and before the callable runs,
    /// which is what lets the slow path give its rate-limit permit back.
    async fn generate(&self, prompt: &str) -> Result<String, CoreError> {
        let slot = Arc::clone(provider_slots())
            .try_acquire_owned()
            .map_err(|_| {
                REFUSED_AT_CAPACITY.fetch_add(1, Ordering::SeqCst);
                CoreError::LLMAtCapacity(format!(
                    "{MAX_PROVIDER_THREADS} callables are already running, so this call \
                     was not started"
                ))
            })?;
        let abandoned = Arc::new(AtomicBool::new(false));
        let _abandon_on_drop = AbandonOnDrop(Arc::clone(&abandoned));
        let callable = Arc::clone(&self.callable);
        let prompt = prompt.to_owned();

        // On a blocking thread, never on a runtime worker: the call waits for
        // the GIL, and that wait must not stall the timer that bounds it.
        tokio::task::spawn_blocking(move || {
            // Held until the callable returns, however long after its caller
            // stopped waiting.
            let _slot = slot;
            Python::attach(|py| {
                // Timed out while waiting for the GIL: start nothing. Work
                // begun for a caller that has already failed is work nobody
                // receives.
                if abandoned.load(Ordering::SeqCst) {
                    return Err("abandoned before the callable started".to_string());
                }
                callable
                    .call1(py, (prompt,))
                    .and_then(|answer| answer.extract::<String>(py))
                    .map_err(|e| e.to_string())
            })
        })
        .await
        .map_err(|e| {
            CoreError::LLMServiceError(format!("the provider callable did not complete: {e}"))
        })?
        .map_err(CoreError::LLMServiceError)
    }

    /// A running Python function cannot be interrupted: after a timeout it
    /// runs on, so the slow path must not start another beside it.
    fn cancellation(&self) -> CallCancellation {
        CallCancellation::NotCancellable
    }
}

/// Python-accessible digression level enum
#[pyclass(name = "DigressionLevel", from_py_object)]
#[derive(Clone)]
struct PyDigressionLevel {
    inner: DigressionLevel,
}

#[pymethods]
impl PyDigressionLevel {
    #[getter]
    fn value(&self) -> String {
        match self.inner {
            DigressionLevel::Continuation => "continuation".to_string(),
            DigressionLevel::MinorShift => "minor_shift".to_string(),
            DigressionLevel::MajorShift => "major_shift".to_string(),
            DigressionLevel::CompleteChange => "complete_change".to_string(),
            DigressionLevel::TopicDrift => "topic_drift".to_string(),
        }
    }

    #[getter]
    fn score(&self) -> f32 {
        self.inner.to_score()
    }

    fn __repr__(&self) -> String {
        format!("DigressionLevel.{}", self.value())
    }

    fn __str__(&self) -> String {
        self.value()
    }
}

/// Python-accessible detection result
#[pyclass(name = "DigressionResult", from_py_object)]
#[derive(Clone)]
struct PyDigressionResult {
    inner: DetectionResult,
}

#[pymethods]
impl PyDigressionResult {
    #[getter]
    fn level(&self) -> PyDigressionLevel {
        PyDigressionLevel {
            inner: self.inner.level,
        }
    }

    #[getter]
    fn confidence(&self) -> f32 {
        self.inner.confidence
    }

    /// The detected domain, or None when no keyword matched and the LLM named none.
    #[getter]
    fn detected_domain(&self) -> Option<String> {
        self.inner.detected_domain.clone()
    }

    #[getter]
    fn previous_domain(&self) -> Option<String> {
        self.inner.previous_domain.clone()
    }

    #[getter]
    fn method_used(&self) -> String {
        match self.inner.method_used {
            DetectionMethod::FastPath => "fast_path".to_string(),
            DetectionMethod::SlowPath => "slow_path".to_string(),
            DetectionMethod::Hybrid => "hybrid".to_string(),
        }
    }

    /// Whether this query was detected as a follow-up question
    #[getter]
    fn is_followup(&self) -> bool {
        self.inner
            .metadata
            .get("is_followup")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
    }

    /// The verdict the follow-up overlay replaced, when it replaced one.
    ///
    /// `None` on every ordinary result. A string — `"major_shift"`,
    /// `"complete_change"` — when the primary detector called this a
    /// digression and the message turned out to be a follow-up question. The
    /// caller keeps both readings: `level` is the one to act on, this is what
    /// the detector would have said without the history.
    #[getter]
    fn followup_overrode_level(&self) -> Option<String> {
        self.inner
            .metadata
            .get("followup_overrode_level")
            .and_then(|v| v.as_str())
            .map(str::to_string)
    }

    /// Average similarity score (for topic drift results)
    #[getter]
    fn avg_similarity(&self) -> Option<f64> {
        self.inner
            .metadata
            .get("avg_similarity")
            .and_then(|v| v.as_f64())
    }

    fn __repr__(&self) -> String {
        format!(
            "DigressionResult(level={}, confidence={:.2}, domain={:?})",
            self.level().value(),
            self.confidence(),
            self.detected_domain()
        )
    }
}

/// The limits in force, as a plain dict — readable, printable, and the same
/// three names a constructor takes.
fn limits_dict(py: Python<'_>, limits: InputLimits) -> PyResult<Py<PyAny>> {
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("max_message_bytes", limits.max_message_bytes)?;
    dict.set_item("max_history_messages", limits.max_history_messages)?;
    dict.set_item("max_history_bytes", limits.max_history_bytes)?;
    Ok(dict.into())
}

/// The input limits a Python constructor asked for: what it passed, and the
/// default for whatever it left out.
///
/// `None` everywhere is the default — that is the overwhelmingly common call
/// and it must not force a caller to know three numbers.
fn to_input_limits(
    max_message_bytes: Option<usize>,
    max_history_messages: Option<usize>,
    max_history_bytes: Option<usize>,
) -> PyResult<InputLimits> {
    let defaults = InputLimits::default();
    let limits = InputLimits {
        max_message_bytes: max_message_bytes.unwrap_or(defaults.max_message_bytes),
        max_history_messages: max_history_messages.unwrap_or(defaults.max_history_messages),
        max_history_bytes: max_history_bytes.unwrap_or(defaults.max_history_bytes),
    };
    limits.validate().map_err(to_py_err)?;
    Ok(limits)
}

/// Python-accessible fast-path detector
#[pyclass(name = "FastPathDetector")]
struct PyFastPathDetector {
    inner: Arc<FastPathDetector>,
}

#[pymethods]
impl PyFastPathDetector {
    /// `max_message_bytes` is how much of a message the keyword scan reads.
    /// Framing and scanning grow with the message, so an unbounded one is
    /// unbounded work on the request path. A domain keyword appears in the
    /// first sentences or not at all. Default 10 000; raises ValueError at 0.
    #[new]
    #[pyo3(signature = (
        cache_size=1000,
        cache_ttl_seconds=3600,
        max_message_bytes=None,
        max_history_messages=None,
        max_history_bytes=None
    ))]
    fn new(
        cache_size: usize,
        cache_ttl_seconds: u64,
        max_message_bytes: Option<usize>,
        max_history_messages: Option<usize>,
        max_history_bytes: Option<usize>,
    ) -> PyResult<Self> {
        let limits = to_input_limits(max_message_bytes, max_history_messages, max_history_bytes)?;
        Ok(Self {
            inner: Arc::new(
                FastPathDetector::with_limits(cache_size, cache_ttl_seconds, limits)
                    .map_err(to_py_err)?,
            ),
        })
    }

    /// The input limits in force, as a dict.
    #[getter]
    fn limits(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        limits_dict(py, self.inner.limits())
    }

    /// Load keywords from a list of (name, keywords, weight) tuples.
    ///
    /// Raises ValueError for a weight that is not a finite number of 0 or
    /// more, a domain listed twice, or a keyword with no letter or digit.
    fn load_keywords(
        &self,
        py: Python<'_>,
        categories: Vec<(String, Vec<String>, f32)>,
    ) -> PyResult<()> {
        let categories = to_categories(categories)?;
        let rt = runtime()?;
        py.detach(|| rt.block_on(self.inner.load_keywords(categories)))
            .map_err(to_py_err)
    }

    /// Detect digression in a message
    #[pyo3(signature = (message, previous_domain=None))]
    fn detect(
        &self,
        py: Python<'_>,
        message: String,
        previous_domain: Option<String>,
    ) -> PyResult<PyDigressionResult> {
        let rt = runtime()?;
        let result = py
            .detach(|| rt.block_on(self.inner.detect(&message, previous_domain.as_deref())))
            .map_err(to_py_err)?;

        Ok(PyDigressionResult { inner: result })
    }
}

/// Python-accessible unified digression detector
#[pyclass(name = "DigressionDetector")]
struct PyDigressionDetector {
    inner: CoreDetector,
    fast_path: Arc<FastPathDetector>,
    strategy: DetectionStrategy,
}

impl PyDigressionDetector {
    fn ensure_fast_path_ready(&self, py: Python<'_>) -> PyResult<()> {
        // Block on a read of the matcher to confirm at least one keyword was loaded.
        // detect()/detect_with_context() entering a fast-path strategy before
        // keywords are loaded would otherwise silently return a Continuation
        // verdict for every message — surface that as a clear config error.
        let needs_fast_path = matches!(
            self.strategy,
            DetectionStrategy::FastOnly
                | DetectionStrategy::FastThenSlow
                | DetectionStrategy::Hybrid
        );
        if !needs_fast_path {
            return Ok(());
        }
        let rt = runtime()?;
        let loaded = py.detach(|| rt.block_on(self.fast_path.has_keywords()));
        if !loaded {
            return Err(PyRuntimeError::new_err(
                "DigressionDetector fast-path is not initialized: call load_keywords(...) \
                 before detect()/detect_with_context() when strategy is fast_only, \
                 fast_then_slow, or hybrid.",
            ));
        }
        Ok(())
    }
}

#[pymethods]
impl PyDigressionDetector {
    /// Create a new detector.
    ///
    /// `fast_path` is an optional preconfigured `FastPathDetector` whose
    /// keywords have already been loaded. When omitted, an empty fast-path
    /// detector is created; in that case you MUST call `load_keywords(...)`
    /// before invoking `detect()`/`detect_with_context()` with a strategy
    /// that uses the fast path (`fast_only`, `fast_then_slow`, `hybrid`).
    ///
    /// `llm` is the slow path's model: a callable taking the prompt (str) and
    /// returning the model's answer (str). Without it the slow path is a local
    /// heuristic. Each call is limited to `llm_timeout_seconds` (30 by
    /// default) and tried up to `max_retries` times.
    #[new]
    #[pyo3(signature = (
        strategy="fast_only",
        confidence_threshold=0.7,
        cache_size=1000,
        cache_ttl_seconds=3600,
        fast_path=None,
        llm=None,
        llm_timeout_seconds=None,
        max_retries=3,
        max_message_bytes=None,
        max_history_messages=None,
        max_history_bytes=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        strategy: &str,
        confidence_threshold: f32,
        cache_size: usize,
        cache_ttl_seconds: u64,
        fast_path: Option<&PyFastPathDetector>,
        llm: Option<Py<PyAny>>,
        llm_timeout_seconds: Option<f64>,
        max_retries: usize,
        max_message_bytes: Option<usize>,
        max_history_messages: Option<usize>,
        max_history_bytes: Option<usize>,
    ) -> PyResult<Self> {
        let strategy = DetectionStrategy::parse(strategy).ok_or_else(|| {
            PyValueError::new_err(format!(
                "Invalid strategy: {}. Use: fast_only, slow_only, fast_then_slow, hybrid",
                strategy
            ))
        })?;

        let llm_timeout = match llm_timeout_seconds {
            None => DEFAULT_LLM_TIMEOUT,
            Some(seconds) => Duration::try_from_secs_f64(seconds)
                .ok()
                .filter(|timeout| !timeout.is_zero())
                .ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "llm_timeout_seconds must be a finite number above 0, got {seconds}"
                    ))
                })?,
        };

        let llm_service = match llm {
            None => None,
            Some(callable) => {
                if !callable.bind(py).is_callable() {
                    return Err(PyTypeError::new_err(
                        "llm must be a callable taking the prompt (str) and returning \
                         the model's answer (str)",
                    ));
                }
                Some(Arc::new(PyLlmService {
                    callable: Arc::new(callable),
                }) as Arc<dyn LlmService>)
            }
        };

        // A fast path passed in brings its own limits; one built here takes
        // what this call asked for. Either way the drift overlay reads under
        // the same numbers — see `DigressionDetector::new`.
        let fast_path_arc = match fast_path {
            Some(fp) => {
                if max_message_bytes.is_some()
                    || max_history_messages.is_some()
                    || max_history_bytes.is_some()
                {
                    return Err(PyValueError::new_err(
                        "pass input limits to FastPathDetector, or pass fast_path — not both: \
                         the detector reads the limits off the fast path it was given",
                    ));
                }
                fp.inner.clone()
            }
            None => {
                let limits =
                    to_input_limits(max_message_bytes, max_history_messages, max_history_bytes)?;
                Arc::new(
                    FastPathDetector::with_limits(cache_size, cache_ttl_seconds, limits)
                        .map_err(to_py_err)?,
                )
            }
        };
        let slow_path = Arc::new(
            SlowPathDetector::with_settings(
                llm_service,
                cache_size,
                cache_ttl_seconds,
                max_retries,
                RateLimitConfig::default(),
                PromptLimits::default(),
                llm_timeout,
            )
            .map_err(to_py_err)?,
        );

        let detector = CoreDetector::new(
            fast_path_arc.clone(),
            slow_path,
            strategy,
            confidence_threshold,
        )
        .map_err(to_py_err)?;

        Ok(Self {
            inner: detector,
            fast_path: fast_path_arc,
            strategy,
        })
    }

    /// Load keywords for fast-path detection.
    ///
    /// Categories are `(name, keywords, weight)` tuples — same shape as
    /// `FastPathDetector.load_keywords`. Calling this after construction is
    /// the canonical way to initialize the fast path when no preconfigured
    /// detector was supplied to `__init__`.
    fn load_keywords(
        &self,
        py: Python<'_>,
        categories: Vec<(String, Vec<String>, f32)>,
    ) -> PyResult<()> {
        let categories = to_categories(categories)?;
        let rt = runtime()?;
        py.detach(|| rt.block_on(self.fast_path.load_keywords(categories)))
            .map_err(to_py_err)
    }

    /// Detect digression in a message
    #[pyo3(signature = (message, previous_domain=None))]
    fn detect(
        &self,
        py: Python<'_>,
        message: String,
        previous_domain: Option<String>,
    ) -> PyResult<PyDigressionResult> {
        self.ensure_fast_path_ready(py)?;
        let rt = runtime()?;
        let result = py
            .detach(|| rt.block_on(self.inner.detect(&message, previous_domain.as_deref())))
            .map_err(to_py_err)?;

        Ok(PyDigressionResult { inner: result })
    }

    /// Detect digression with conversation context
    #[pyo3(signature = (message, context, previous_domain=None))]
    fn detect_with_context(
        &self,
        py: Python<'_>,
        message: String,
        context: Vec<String>,
        previous_domain: Option<String>,
    ) -> PyResult<PyDigressionResult> {
        self.ensure_fast_path_ready(py)?;
        let rt = runtime()?;
        let result = py
            .detach(|| {
                rt.block_on(self.inner.detect_with_context(
                    &message,
                    &context,
                    previous_domain.as_deref(),
                ))
            })
            .map_err(to_py_err)?;

        Ok(PyDigressionResult { inner: result })
    }
}

/// Python-accessible topic drift result
#[pyclass(name = "TopicDriftResult", from_py_object)]
#[derive(Clone)]
struct PyTopicDriftResult {
    inner: lisaba_digression_core::TopicDriftResult,
}

#[pymethods]
impl PyTopicDriftResult {
    #[getter]
    fn is_drift(&self) -> bool {
        self.inner.is_drift
    }

    #[getter]
    fn avg_similarity(&self) -> f32 {
        self.inner.avg_similarity
    }

    #[getter]
    fn is_followup(&self) -> bool {
        self.inner.is_followup
    }

    fn __repr__(&self) -> String {
        format!(
            "TopicDriftResult(is_drift={}, avg_similarity={:.3}, is_followup={})",
            self.inner.is_drift, self.inner.avg_similarity, self.inner.is_followup
        )
    }
}

/// Python-accessible topic drift detector
#[pyclass(name = "TopicDriftDetector")]
struct PyTopicDriftDetector {
    inner: TopicDriftDetector,
}

#[pymethods]
impl PyTopicDriftDetector {
    /// Raises ValueError unless `similarity_threshold` is a finite number from
    /// 0 to 1 and `max_history_window` is at least 1.
    #[new]
    ///
    /// `max_history_window` is how many earlier turns are compared — it is the
    /// same number as `max_history_messages` and is spelled both ways for the
    /// callers that already use it. `max_history_bytes` caps the total size of
    /// those turns: keyword extraction walks every byte of every entry, so a
    /// long-running session is otherwise unbounded work per message. Entries
    /// are taken newest-first and the walk stops at the first one that does
    /// not fit, because a history with a hole in the middle is not a
    /// conversation.
    #[pyo3(signature = (
        similarity_threshold=0.3,
        max_history_window=5,
        min_keyword_count=2,
        min_query_words=3,
        max_message_bytes=None,
        max_history_bytes=None
    ))]
    fn new(
        similarity_threshold: f32,
        max_history_window: usize,
        min_keyword_count: usize,
        min_query_words: usize,
        max_message_bytes: Option<usize>,
        max_history_bytes: Option<usize>,
    ) -> PyResult<Self> {
        let limits = to_input_limits(
            max_message_bytes,
            Some(max_history_window),
            max_history_bytes,
        )?;
        Ok(Self {
            inner: TopicDriftDetector::with_limits(
                similarity_threshold,
                limits,
                min_keyword_count,
                min_query_words,
            )
            .map_err(to_py_err)?,
        })
    }

    /// The input limits in force, as a dict.
    #[getter]
    fn limits(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        limits_dict(py, self.inner.limits())
    }

    /// Detect topic drift by comparing current query against conversation history
    fn detect_drift(
        &self,
        py: Python<'_>,
        current_query: String,
        previous_queries: Vec<String>,
    ) -> PyTopicDriftResult {
        PyTopicDriftResult {
            inner: py.detach(|| self.inner.detect_drift(&current_query, &previous_queries)),
        }
    }

    /// Extract keywords from text (for debugging / inspection)
    fn extract_keywords(&self, text: &str) -> Vec<String> {
        self.inner.extract_keywords(text).into_iter().collect()
    }
}

/// Python module
#[pymodule]
fn lisaba_digression(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDigressionLevel>()?;
    m.add_class::<PyDigressionResult>()?;
    m.add_class::<PyFastPathDetector>()?;
    m.add_class::<PyDigressionDetector>()?;
    m.add_class::<PyTopicDriftDetector>()?;
    m.add_class::<PyTopicDriftResult>()?;
    m.add("DigressionError", m.py().get_type::<DigressionError>())?;
    m.add("LlmProviderError", m.py().get_type::<LlmProviderError>())?;
    m.add("LlmTimeoutError", m.py().get_type::<LlmTimeoutError>())?;
    m.add("MAX_CONCURRENT_LLM_CALLS", MAX_PROVIDER_THREADS)?;
    m.add_function(wrap_pyfunction!(llm_calls_refused_at_capacity, m)?)?;
    Ok(())
}
