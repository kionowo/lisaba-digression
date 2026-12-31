//! Slow-path digression detection using LLM analysis.

use crate::error::{
    is_unit_interval, require_finite_non_negative, DigressionError, DigressionResult,
};
use crate::limits::truncate_on_char_boundary;
use crate::llm::{CallCancellation, LlmService};
use crate::types::{DetectionMethod, DetectionResult, DigressionLevel};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::RwLock;
use tracing::{debug, warn};

/// How long one provider call may run before it counts as a failed attempt,
/// when a deployment does not say. Each retry gets the whole timeout again.
pub const DEFAULT_LLM_TIMEOUT: Duration = Duration::from_secs(30);

/// The most of a provider's domain name and reasoning kept in a result.
///
/// Both come from the provider and are cached for the TTL, so a provider
/// answering with a megabyte of reasoning would otherwise be stored whole.
const MAX_STORED_DOMAIN_BYTES: usize = 256;
const MAX_STORED_REASONING_BYTES: usize = 2_000;

/// LLM response for digression analysis.
#[derive(Debug, Deserialize, Serialize)]
struct LLMDigressionResponse {
    level: String,
    confidence: f32,
    detected_domain: Option<String>,
    reasoning: String,
}

/// How large a prompt may get, and out of what.
///
/// **Why a total and not four separate caps.** The old code capped the current
/// message at 10 000 bytes and the history at 50 ENTRIES, and no entry had a
/// size at all. Fifty turns of a long conversation is an unbounded prompt: the
/// budget was expressed in a unit that does not measure the thing being bounded.
///
/// `max_prompt_bytes` is the one that matters — everything else is a share of
/// it. The per-part caps stop one part from eating the whole budget before the
/// others are considered.
#[derive(Debug, Clone, Copy)]
pub struct PromptLimits {
    /// The whole prompt: instructions, domain, history and current message.
    pub max_prompt_bytes: usize,
    /// The current message, before the history is considered.
    pub max_message_bytes: usize,
    /// One history entry. A single 200 KB turn used to enter whole.
    pub max_history_entry_bytes: usize,
    /// How many history entries may be considered at all.
    pub max_history_messages: usize,
}

impl Default for PromptLimits {
    fn default() -> Self {
        Self {
            max_prompt_bytes: 24_000,
            max_message_bytes: 10_000,
            max_history_entry_bytes: 2_000,
            max_history_messages: 50,
        }
    }
}

impl PromptLimits {
    /// Reject limits under which no useful prompt can be built.
    ///
    /// `max_history_messages` of 0 is allowed: it sends no history. Whether
    /// `max_prompt_bytes` leaves room for the instructions is checked when a
    /// prompt is built, because the room needed depends on the domain name.
    pub fn validate(&self) -> DigressionResult<()> {
        if self.max_prompt_bytes == 0 {
            return Err(DigressionError::ConfigurationError(
                "max_prompt_bytes must be at least 1".to_string(),
            ));
        }
        if self.max_message_bytes == 0 {
            return Err(DigressionError::ConfigurationError(
                "max_message_bytes must be at least 1: with 0 every message is sent empty"
                    .to_string(),
            ));
        }
        if self.max_history_messages > 0 && self.max_history_entry_bytes == 0 {
            return Err(DigressionError::ConfigurationError(
                "max_history_entry_bytes must be at least 1 when max_history_messages is \
                 not 0; set max_history_messages to 0 to send no history"
                    .to_string(),
            ));
        }
        Ok(())
    }
}

/// Heading above the conversation history. Named so its cost can be charged to
/// the budget rather than added to the prompt behind the budget's back.
const HISTORY_HEADING: &str = "Conversation history:\n";

/// Token bucket rate limiter state
#[derive(Debug, Clone)]
struct TokenBucket {
    permits: usize,
    max_permits: usize,
    last_refill: Instant,
    refill_rate: f32,
}

impl TokenBucket {
    fn new(max_permits: usize, refill_rate: f32) -> Self {
        Self {
            permits: max_permits,
            max_permits,
            last_refill: Instant::now(),
            refill_rate,
        }
    }

    fn try_consume(&mut self) -> bool {
        let now = Instant::now();
        let elapsed = now.duration_since(self.last_refill).as_secs_f32();
        let refill_amount = (elapsed * self.refill_rate) as usize;

        if refill_amount > 0 {
            // Saturating: a very high refill rate turns into `usize::MAX`, and
            // adding to it overflowed.
            self.permits = self
                .permits
                .saturating_add(refill_amount)
                .min(self.max_permits);
            // Only the time those permits took: the rest counts for the next.
            // Dropped, frequent calls were refilled less than the rate.
            let taken = Duration::try_from_secs_f32(refill_amount as f32 / self.refill_rate);
            self.last_refill = taken
                .ok()
                .and_then(|taken| self.last_refill.checked_add(taken))
                .map_or(now, |at| at.min(now));
        }

        if self.permits > 0 {
            self.permits -= 1;
            true
        } else {
            false
        }
    }

    /// Give back a permit taken for a call that never reached the provider.
    fn refund(&mut self) {
        self.permits = self.permits.saturating_add(1).min(self.max_permits);
    }
}

/// How often this detector may call the LLM PROVIDER.
///
/// A provider's own limit is what this exists to stay under, so the settings
/// belong to the deployment that knows which provider it is talking to. They
/// used to be `TokenBucket::new(10, 2.0)` written into the constructor beside a
/// `TODO`.
#[derive(Debug, Clone, Copy)]
pub struct RateLimitConfig {
    /// Calls available in a burst.
    pub permits: usize,
    /// Calls returned to the bucket per second.
    pub refill_per_second: f32,
}

impl Default for RateLimitConfig {
    fn default() -> Self {
        Self {
            permits: 10,
            refill_per_second: 2.0,
        }
    }
}

impl RateLimitConfig {
    /// Reject a limit that allows no call, or a refill rate that is not a
    /// finite number of 0 or more. A refill of 0 is allowed: `permits` calls,
    /// then none.
    pub fn validate(&self) -> DigressionResult<()> {
        if self.permits == 0 {
            return Err(DigressionError::ConfigurationError(
                "permits must be at least 1: with 0 no provider call is ever allowed".to_string(),
            ));
        }
        require_finite_non_negative("refill_per_second", self.refill_per_second)
    }
}

/// The prompt, and how much of the input made it in.
struct Prompt<'a> {
    text: String,
    /// The current message as it was sent: cut to its budget.
    message: &'a str,
    /// How many history entries were sent.
    history_kept: usize,
}

/// The JSON inside a Markdown code block, when the model put it in one: many do,
/// asked not to.
fn without_code_fence(answer: &str) -> &str {
    let answer = answer.trim();
    let Some(inside) = answer.strip_prefix("```") else {
        return answer;
    };
    let inside = inside.strip_suffix("```").unwrap_or(inside);
    // The language, if it is named: "json".
    inside
        .trim_start_matches(|c: char| c.is_ascii_alphanumeric())
        .trim()
}

/// The words of `text`: runs of letters and digits.
fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !c.is_alphanumeric())
}

fn has_word(text: &str, wanted: &[&str]) -> bool {
    words(text).any(|word| wanted.contains(&word))
}

fn has_word_starting(text: &str, starts: &[&str]) -> bool {
    words(text).any(|word| starts.iter().any(|start| word.starts_with(start)))
}

/// Slow-path detector using LLM analysis.
pub struct SlowPathDetector {
    llm_service: Option<Arc<dyn LlmService>>,
    /// Keyed by a digest of the prompt; see `detect_with_context`.
    cache: Arc<moka::future::Cache<[u8; 32], DetectionResult>>,
    rate_limiter: Arc<RwLock<TokenBucket>>,
    max_retries: usize,
    prompt_limits: PromptLimits,
    llm_timeout: Duration,
}

impl SlowPathDetector {
    /// Create a new slow-path detector without LLM service
    pub fn new(cache_size: usize, cache_ttl_seconds: u64, max_retries: usize) -> Self {
        Self::with_llm_service(None, cache_size, cache_ttl_seconds, max_retries)
    }

    /// Create a new slow-path detector with LLM service
    pub fn with_llm_service(
        llm_service: Option<Arc<dyn LlmService>>,
        cache_size: usize,
        cache_ttl_seconds: u64,
        max_retries: usize,
    ) -> Self {
        Self::build(
            llm_service,
            cache_size,
            cache_ttl_seconds,
            max_retries,
            RateLimitConfig::default(),
            PromptLimits::default(),
            DEFAULT_LLM_TIMEOUT,
        )
    }

    /// Create a detector with the rate limit, the prompt budget and the
    /// provider timeout spelled out.
    ///
    /// The first two used to be constants in the constructor, one of them
    /// beside a `TODO` saying it should be configurable. A deployment knows
    /// which provider it calls and what that provider allows; this crate does
    /// not. `llm_timeout` bounds each attempt; the other constructors use
    /// [`DEFAULT_LLM_TIMEOUT`].
    ///
    /// Returns `ConfigurationError` when `max_retries` is 0 (the provider is
    /// never called), `llm_timeout` is zero (every call fails at once), or
    /// [`RateLimitConfig::validate`] or [`PromptLimits::validate`] refuses.
    pub fn with_settings(
        llm_service: Option<Arc<dyn LlmService>>,
        cache_size: usize,
        cache_ttl_seconds: u64,
        max_retries: usize,
        rate_limit: RateLimitConfig,
        prompt_limits: PromptLimits,
        llm_timeout: Duration,
    ) -> DigressionResult<Self> {
        if max_retries == 0 {
            return Err(DigressionError::ConfigurationError(
                "max_retries must be at least 1: with 0 the provider is never called".to_string(),
            ));
        }
        if llm_timeout.is_zero() {
            return Err(DigressionError::ConfigurationError(
                "llm_timeout must be above zero: with zero every provider call fails at once"
                    .to_string(),
            ));
        }
        rate_limit.validate()?;
        prompt_limits.validate()?;
        Ok(Self::build(
            llm_service,
            cache_size,
            cache_ttl_seconds,
            max_retries,
            rate_limit,
            prompt_limits,
            llm_timeout,
        ))
    }

    fn build(
        llm_service: Option<Arc<dyn LlmService>>,
        cache_size: usize,
        cache_ttl_seconds: u64,
        max_retries: usize,
        rate_limit: RateLimitConfig,
        prompt_limits: PromptLimits,
        llm_timeout: Duration,
    ) -> Self {
        let cache = moka::future::Cache::builder()
            .max_capacity(cache_size as u64)
            .time_to_live(std::time::Duration::from_secs(cache_ttl_seconds))
            .build();

        let rate_limiter = TokenBucket::new(rate_limit.permits, rate_limit.refill_per_second);

        Self {
            llm_service,
            cache: Arc::new(cache),
            rate_limiter: Arc::new(RwLock::new(rate_limiter)),
            max_retries,
            prompt_limits,
            llm_timeout,
        }
    }

    #[cfg(test)]
    pub(crate) async fn cached_entries(&self) -> u64 {
        self.cache.run_pending_tasks().await;
        self.cache.entry_count()
    }

    /// Detect digression using LLM
    pub async fn detect(
        &self,
        message: &str,
        previous_domain: Option<&str>,
    ) -> DigressionResult<DetectionResult> {
        self.detect_with_context(message, &[], previous_domain)
            .await
    }

    /// Detect digression with conversation context
    pub async fn detect_with_context(
        &self,
        message: &str,
        context: &[String],
        previous_domain: Option<&str>,
    ) -> DigressionResult<DetectionResult> {
        // The cache key is a digest of the PROMPT, not of the raw input.
        //
        // The raw message went into the key whole, so each distinct message
        // was stored for the TTL however large it was. The prompt is bounded
        // by `PromptLimits` and its digest is 32 bytes. It is also the right
        // identity: two inputs that build the same prompt — a message that
        // differs only past its cut, history older than the budget reaches —
        // are the same question and share one answer.
        let prompt = self.build_prompt(message, context, previous_domain)?;
        let cache_key: [u8; 32] = Sha256::digest(prompt.text.as_bytes()).into();

        // One provider call per prompt, however many callers ask at once.
        //
        // Look-up, miss, call, insert used to be four separate steps, so N
        // concurrent requests carrying the same prompt — the same question
        // arriving from N sessions, a retry storm after a timeout, a page
        // whose widgets each ask — all missed the cache together and each
        // called the provider. N calls billed, N rate-limiter tokens spent,
        // and N-1 answers thrown away when they landed on the same key.
        //
        // `try_get_with` is moka's single flight: the first caller for a key
        // runs the future, the rest wait on it, and they all receive the one
        // outcome. A failure is given to every waiter and is NOT cached, so
        // the next request after a failure calls the provider again — which is
        // what a transient timeout needs.
        //
        // **No token is spent here.** The limiter protects the LLM PROVIDER, and
        // this function does not call one — it may not even have one. Charging
        // at the door meant a deployment with no `llm_service` at all, whose
        // slow path is a pure local heuristic touching no network, failed on its
        // eleventh uncached message with "Rate limit exceeded". Consumption
        // happens where the call happens; see `call_llm_service`.
        self.cache
            .try_get_with(cache_key, async {
                self.call_llm_with_retry(&prompt, previous_domain).await
            })
            .await
            // Every waiter is handed the leader's error. `try_get_with` shares
            // it as an `Arc`, and the caller's signature is an owned error.
            .map_err(|shared: Arc<DigressionError>| (*shared).clone())
    }

    async fn call_llm_with_retry(
        &self,
        prompt: &Prompt<'_>,
        previous_domain: Option<&str>,
    ) -> DigressionResult<DetectionResult> {
        let mut attempts = 0;
        let mut last_error = None;

        // A failed attempt and a rejected answer are retried. A misconfigured
        // prompt budget never reaches this loop: `build_prompt` refuses it
        // before the first attempt.
        while attempts < self.max_retries {
            match self.call_llm(prompt, previous_domain).await {
                Ok(result) => return Ok(result),
                // Refused before it started. Nothing ran, so there is nothing
                // to wait out, and a retry after a backoff would start work
                // later for a call the provider reported refused.
                Err(e @ DigressionError::LLMAtCapacity(_)) => return Err(e),
                Err(e) => {
                    attempts += 1;
                    // A timed-out call the provider cannot cancel is still
                    // running. A retry would start a second call beside it:
                    // invisible to the caller, and paid for twice.
                    let still_running = matches!(e, DigressionError::LLMTimeout(_))
                        && self.llm_service.as_ref().is_some_and(|service| {
                            service.cancellation() == CallCancellation::NotCancellable
                        });
                    last_error = Some(e);
                    if still_running {
                        break;
                    }

                    if attempts < self.max_retries {
                        let delay_ms = (100u64 << attempts.min(10)).min(60_000);
                        let delay = std::time::Duration::from_millis(delay_ms);
                        debug!(
                            "LLM call failed, retrying in {:?} (attempt {}/{})",
                            delay, attempts, self.max_retries
                        );
                        tokio::time::sleep(delay).await;
                    }
                }
            }
        }

        Err(last_error.unwrap_or_else(|| {
            DigressionError::LLMServiceError("Max retries exceeded".to_string())
        }))
    }

    async fn call_llm(
        &self,
        prompt: &Prompt<'_>,
        previous_domain: Option<&str>,
    ) -> DigressionResult<DetectionResult> {
        debug!("Calling LLM for digression detection");

        if let Some(llm_service) = &self.llm_service {
            self.call_llm_service(llm_service, &prompt.text, previous_domain)
                .await
        } else {
            debug!("LLM service not available, using heuristic-based detection");
            // The heuristic reads what the prompt holds — the message as cut,
            // the history as kept — so the answer cached under the prompt's
            // digest is right for every input that builds that prompt.
            let level = self.analyze_digression_level(prompt.message, previous_domain);
            let confidence =
                self.calculate_confidence(prompt.message, prompt.history_kept, previous_domain);

            let mut result = DetectionResult::new(level, confidence, DetectionMethod::SlowPath);
            result.detected_domain = self.extract_domain_from_message(prompt.message);
            result.previous_domain = previous_domain.map(str::to_string);
            Ok(result)
        }
    }

    async fn call_llm_service(
        &self,
        llm_service: &Arc<dyn LlmService>,
        prompt: &str,
        previous_domain: Option<&str>,
    ) -> DigressionResult<DetectionResult> {
        // **Here, and once per attempt that actually reaches the provider.**
        //
        // A retry is another call, and the provider counts it — a limiter that
        // charged only the first attempt would let `max_retries` calls through
        // for one token, which is the opposite of protection when the provider
        // is failing and every request is retrying.
        if !self.check_rate_limit().await {
            warn!("Rate limit exceeded for the LLM provider");
            return Err(DigressionError::LLMServiceError(
                "Rate limit exceeded".to_string(),
            ));
        }

        // Bounded. A provider that never answered held the detection — and its
        // caller — forever, and no retry could start because no attempt ended.
        let llm_response =
            match tokio::time::timeout(self.llm_timeout, llm_service.generate(prompt)).await {
                // Refused before it started: the provider did no work, so the
                // permit goes back. Kept, every refusal spent one, and with no
                // refill a burst of refusals left no permit for the first call
                // that capacity would have let through.
                Ok(Err(e @ DigressionError::LLMAtCapacity(_))) => {
                    self.refund_rate_limit().await;
                    return Err(e);
                }
                Ok(answer) => answer.map_err(|e| match e {
                    DigressionError::LLMServiceError(message) => {
                        DigressionError::LLMServiceError(format!("LLM call failed: {message}"))
                    }
                    other => other,
                })?,
                Err(_) => {
                    warn!("LLM provider did not answer within {:?}", self.llm_timeout);
                    return Err(DigressionError::LLMTimeout(self.llm_timeout));
                }
            };

        let answer = without_code_fence(&llm_response);
        let parsed: LLMDigressionResponse = serde_json::from_str(answer).map_err(|e| {
            DigressionError::LLMInvalidResponse(format!("not the JSON the prompt asks for: {}", e))
        })?;

        // Only the four levels the prompt offers. Anything else — a typo, a
        // blank, a level the prompt never mentions — used to become
        // `MinorShift`, which was returned and cached as if the model had said
        // it. It is a bad answer: an error, which the retry loop retries and
        // the cache never stores.
        let level = match parsed.level.trim().to_lowercase().as_str() {
            "continuation" => DigressionLevel::Continuation,
            "minor_shift" => DigressionLevel::MinorShift,
            "major_shift" => DigressionLevel::MajorShift,
            "complete_change" => DigressionLevel::CompleteChange,
            _ => {
                warn!("LLM answered an undocumented level {:?}", parsed.level);
                return Err(DigressionError::LLMInvalidResponse(format!(
                    "level {:?} is not one of continuation, minor_shift, major_shift, \
                     complete_change",
                    truncate_on_char_boundary(&parsed.level, 64)
                )));
            }
        };

        // The same contract as a configured threshold: a finite number from 0
        // to 1. An out-of-range value used to be clamped, so a reply of -3 or
        // 42 became a confident verdict and was cached like a real one.
        if !is_unit_interval(parsed.confidence) {
            return Err(DigressionError::LLMInvalidResponse(format!(
                "confidence {} is not a finite number from 0 to 1",
                parsed.confidence
            )));
        }
        let confidence = parsed.confidence;
        let reasoning = truncate_on_char_boundary(&parsed.reasoning, MAX_STORED_REASONING_BYTES);
        let mut result = DetectionResult::new(level, confidence, DetectionMethod::SlowPath)
            .with_metadata("reasoning".to_string(), serde_json::json!(reasoning));
        // A provider naming no domain — null, missing or blank — names none.
        // It used to become `Some("")`, which hid the fast path's domain in a
        // hybrid detection.
        result.detected_domain = parsed
            .detected_domain
            .as_deref()
            .map(str::trim)
            .filter(|domain| !domain.is_empty())
            .map(|domain| truncate_on_char_boundary(domain, MAX_STORED_DOMAIN_BYTES).to_string());
        result.previous_domain = previous_domain.map(str::to_string);
        Ok(result)
    }

    fn analyze_digression_level(
        &self,
        message: &str,
        previous_domain: Option<&str>,
    ) -> DigressionLevel {
        let lower = message.to_lowercase();

        // Whole words: "but" is in "distribution".
        if has_word(&lower, &["but", "however"]) || lower.contains("by the way") {
            return DigressionLevel::MajorShift;
        }

        if has_word(&lower, &["anyway", "anyways"])
            || lower.contains("speaking of")
            || lower.contains("talking about")
        {
            return DigressionLevel::MinorShift;
        }

        if previous_domain.is_none() {
            return DigressionLevel::MinorShift;
        }

        DigressionLevel::Continuation
    }

    fn calculate_confidence(
        &self,
        message: &str,
        history_kept: usize,
        previous_domain: Option<&str>,
    ) -> f32 {
        let mut confidence = 0.5;

        if message.len() > 50 {
            confidence += 0.15;
        }
        if message.len() > 100 {
            confidence += 0.15;
        }

        if history_kept > 0 {
            confidence += 0.1 * (history_kept as f32).min(3.0) / 3.0;
        }

        if previous_domain.is_some() {
            confidence += 0.1;
        }

        confidence.min(1.0)
    }

    /// Assemble the prompt, inside one budget, without panicking.
    ///
    /// **Two defects, both in the four lines that "limited input sizes".**
    ///
    /// The message was cut with `&message[..MAX_MESSAGE_LEN]`, which indexes by
    /// byte and panics when the index is not a character boundary — so any
    /// message whose 10 000th byte fell inside an accent, a CJK character or an
    /// emoji aborted the detection.
    ///
    /// The history was cut to fifty ENTRIES, and no entry had a size. Fifty
    /// turns is not a bound on anything: the prompt grew with whatever people
    /// had typed, and a single long turn went in whole.
    ///
    /// Now there is one budget for the whole prompt. The fixed scaffolding is
    /// measured first, then the current message — which is what is being judged
    /// and so is never dropped for history — then history NEWEST first, until
    /// the budget runs out. The newest turns are the ones a digression is
    /// measured against.
    ///
    /// Returns `ConfigurationError` when the limits cannot fit the scaffolding
    /// and a message at all: that is a configuration mistake, and a caller can
    /// act on it. It used to be a panic, which no caller can.
    fn build_prompt<'a>(
        &self,
        message: &'a str,
        context: &[String],
        previous_domain: Option<&str>,
    ) -> DigressionResult<Prompt<'a>> {
        let limits = self.prompt_limits;

        let header = "Analyze if the following message represents a digression from the current conversation topic.\n\n";
        let instructions = concat!(
            "Respond ONLY with valid JSON (no markdown, no extra text):\n",
            "{\n",
            "  \"level\": \"continuation\" | \"minor_shift\" | \"major_shift\" | \"complete_change\",\n",
            "  \"confidence\": <float 0.0-1.0>,\n",
            "  \"detected_domain\": \"<domain name>\",\n",
            "  \"reasoning\": \"<brief explanation>\"\n",
            "}\n",
        );

        let domain_line = previous_domain
            .map(|d| format!("Current domain: {}\n\n", d))
            .unwrap_or_default();

        // Everything that is not history or the message. If this alone does not
        // fit, no amount of truncation elsewhere will help.
        //
        // The history BLOCK's own framing is counted here too whenever there is
        // any history to consider — its heading and the blank line after it are
        // bytes in the prompt like any other, and leaving them out made the
        // budget a near-miss rather than a bound.
        let history_frame = if context.is_empty() {
            0
        } else {
            HISTORY_HEADING.len() + 1
        };
        let fixed = header.len()
            + instructions.len()
            + domain_line.len()
            + "New message: \n\n".len()
            + history_frame;
        if fixed >= limits.max_prompt_bytes {
            return Err(DigressionError::ConfigurationError(format!(
                "max_prompt_bytes is {} but the instructions and the domain need {} \
                 before any message is added",
                limits.max_prompt_bytes, fixed
            )));
        }

        let mut budget = limits.max_prompt_bytes - fixed;

        // The message first: it is the thing being judged. History is context,
        // and context is what gives way.
        let message = truncate_on_char_boundary(message, limits.max_message_bytes.min(budget));
        budget -= message.len();

        // Newest first while the budget lasts, then rendered oldest-first so the
        // conversation still reads in order.
        let considered = context.len().saturating_sub(limits.max_history_messages);
        let mut kept: Vec<&str> = Vec::new();
        for entry in context[considered..].iter().rev() {
            let entry = truncate_on_char_boundary(entry, limits.max_history_entry_bytes);
            // The line costs its own text, its index, ". " and a newline.
            let cost = entry.len() + (kept.len() + 1).to_string().len() + 3;
            if cost > budget {
                break;
            }
            budget -= cost;
            kept.push(entry);
        }
        kept.reverse();

        let mut prompt = String::with_capacity(limits.max_prompt_bytes.min(64 * 1024));
        prompt.push_str(header);
        prompt.push_str(&domain_line);

        if !kept.is_empty() {
            prompt.push_str(HISTORY_HEADING);
            for (i, msg) in kept.iter().enumerate() {
                prompt.push_str(&format!("{}. {}\n", i + 1, msg));
            }
            prompt.push('\n');
        }

        prompt.push_str(&format!("New message: {}\n\n", message));
        prompt.push_str(instructions);

        Ok(Prompt {
            text: prompt,
            message,
            history_kept: kept.len(),
        })
    }

    fn extract_domain_from_message(&self, message: &str) -> Option<String> {
        let lower = message.to_lowercase();

        if has_word_starting(&lower, &["code", "programming", "software"]) {
            Some("technology".to_string())
        } else if has_word_starting(&lower, &["business", "market", "sales"]) {
            Some("business".to_string())
        } else if has_word_starting(&lower, &["science", "research", "study"]) {
            Some("science".to_string())
        } else {
            Some("general".to_string())
        }
    }

    async fn check_rate_limit(&self) -> bool {
        let mut bucket = self.rate_limiter.write().await;
        bucket.try_consume()
    }

    async fn refund_rate_limit(&self) {
        self.rate_limiter.write().await.refund();
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn the_heuristic_reads_words_not_pieces_of_them() {
        let detector = SlowPathDetector::new(1, 1, 1);
        let level = |m: &str| detector.analyze_digression_level(m, Some("x"));
        assert_eq!(
            level("Show the distribution of a contribution"),
            DigressionLevel::Continuation
        );
        assert_eq!(level("But why?"), DigressionLevel::MajorShift);
        assert_eq!(level("anyway, go on"), DigressionLevel::MinorShift);
        let domain = |m: &str| detector.extract_domain_from_message(m).unwrap();
        assert_eq!(domain("decode a supermarket ticket"), "general");
        assert_eq!(domain("which codes?"), "technology");
        assert_eq!(domain("the markets today"), "business");
    }

    #[test]
    fn a_json_answer_is_read_in_a_code_block_or_not() {
        for answer in [
            "{\"a\": 1}",
            "```json\n{\"a\": 1}\n```",
            " ```\n{\"a\": 1}```\n",
        ] {
            assert_eq!(without_code_fence(answer), "{\"a\": 1}");
        }
    }

    #[test]
    fn a_bucket_asked_often_refills_at_its_rate() {
        // 0.7 s apart at 2 per second: 1.4 permits each time, of which 0.4 was lost.
        let start = Instant::now();
        let mut bucket = TokenBucket::new(1000, 2.0);
        bucket.permits = 0;
        bucket.last_refill = start - Duration::from_millis(1400);
        assert!(bucket.try_consume());
        let left = bucket
            .last_refill
            .duration_since(start - Duration::from_millis(1400));
        assert_eq!(bucket.permits, 1);
        assert!((left.as_secs_f32() - 1.0).abs() < 0.01, "{left:?}");
    }
}
