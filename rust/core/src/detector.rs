//! Unified digression detector that orchestrates detection strategies.

use crate::error::{require_unit_interval, DigressionResult};
use crate::fast_path::FastPathDetector;
use crate::limits::InputLimits;
use crate::llm::LlmService;
use crate::slow_path::{PromptLimits, RateLimitConfig, SlowPathDetector, DEFAULT_LLM_TIMEOUT};
use crate::topic_drift::TopicDriftDetector;
use crate::types::{DetectionMethod, DetectionResult, DigressionLevel};
use std::sync::Arc;
use std::time::Duration;
use tracing::{debug, info};

/// How many earlier turns the drift overlay compares against, unless a caller
/// supplies its own [`TopicDriftDetector`]. The byte budget beside it comes
/// from the fast path's [`InputLimits`], so one setting bounds both detectors.
const DEFAULT_DRIFT_WINDOW: usize = 5;

/// Confidence attached to a verdict the follow-up overlay turned back into a
/// continuation. It is deliberately the same number the drift upgrade uses: in
/// both cases the history overlay, not the primary detector, is what decided,
/// and a caller comparing the two should not read one as the surer.
const FOLLOWUP_OVERRIDE_CONFIDENCE: f32 = 0.8;

/// Detection strategy for digression analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectionStrategy {
    /// Use only fast-path detection
    FastOnly,
    /// Use only slow-path detection
    SlowOnly,
    /// Try fast-path first, fall back to slow-path if confidence is low
    FastThenSlow,
    /// Run both methods and combine results
    Hybrid,
}

impl DetectionStrategy {
    /// Parse strategy from string
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "fast_only" => Some(DetectionStrategy::FastOnly),
            "slow_only" => Some(DetectionStrategy::SlowOnly),
            "fast_then_slow" => Some(DetectionStrategy::FastThenSlow),
            "hybrid" => Some(DetectionStrategy::Hybrid),
            _ => None,
        }
    }
}

impl std::str::FromStr for DetectionStrategy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s).ok_or_else(|| format!("unknown detection strategy: {s}"))
    }
}

/// Unified digression detector that orchestrates detection strategies.
#[allow(dead_code)]
pub struct DigressionDetector {
    fast_path: Arc<FastPathDetector>,
    slow_path: Arc<SlowPathDetector>,
    topic_drift: TopicDriftDetector,
    strategy: DetectionStrategy,
    confidence_threshold: f32,
    slow_path_enabled: bool,
}

impl DigressionDetector {
    /// Create a new digression detector.
    ///
    /// Returns `ConfigurationError` unless `confidence_threshold` is a finite
    /// number from 0 to 1. A NaN threshold made every comparison false, so
    /// `FastThenSlow` took the slow path for every message.
    pub fn new(
        fast_path: Arc<FastPathDetector>,
        slow_path: Arc<SlowPathDetector>,
        strategy: DetectionStrategy,
        confidence_threshold: f32,
    ) -> DigressionResult<Self> {
        require_unit_interval("confidence_threshold", confidence_threshold)?;
        // The drift overlay reads the same input the fast path does, so it is
        // bounded by the same numbers. A caller who tightens the fast path
        // tightens both, which is the point of one `InputLimits`.
        let drift_limits = fast_path
            .limits()
            .with_history_messages(DEFAULT_DRIFT_WINDOW);
        let topic_drift = TopicDriftDetector::with_limits(0.3, drift_limits, 2, 3)?;
        Ok(Self {
            fast_path,
            slow_path,
            topic_drift,
            strategy,
            confidence_threshold,
            slow_path_enabled: true,
        })
    }

    /// Replace the topic-drift overlay with one the caller configured.
    ///
    /// The window and the similarity threshold are judgement calls about a
    /// deployment's conversations; the byte budget is a safety bound. This is
    /// for the first, and it takes the second with it — build the detector
    /// with [`TopicDriftDetector::with_limits`].
    pub fn with_topic_drift(mut self, topic_drift: TopicDriftDetector) -> Self {
        self.topic_drift = topic_drift;
        self
    }

    /// The input limits the drift overlay reads under.
    pub fn input_limits(&self) -> InputLimits {
        self.topic_drift.limits()
    }

    /// Create a new digression detector with LLM service, on the defaults.
    pub fn with_llm_service(
        fast_path: Arc<FastPathDetector>,
        llm_service: Arc<dyn LlmService>,
        strategy: DetectionStrategy,
        confidence_threshold: f32,
    ) -> DigressionResult<Self> {
        Self::with_llm_settings(
            fast_path,
            llm_service,
            strategy,
            confidence_threshold,
            RateLimitConfig::default(),
            PromptLimits::default(),
            DEFAULT_LLM_TIMEOUT,
        )
    }

    /// The same, with the provider's rate limit, the prompt budget and the
    /// provider timeout stated.
    ///
    /// Both used to be constants inside the slow path, one of them beside a
    /// `TODO` saying it should be configurable — so a deployment could not tell
    /// this crate what its own provider allows, and could not bound the prompt
    /// it pays for. They travel from here because this is the constructor an
    /// application calls. `llm_timeout` bounds each provider attempt; the
    /// other constructors use [`DEFAULT_LLM_TIMEOUT`], 30 seconds.
    pub fn with_llm_settings(
        fast_path: Arc<FastPathDetector>,
        llm_service: Arc<dyn LlmService>,
        strategy: DetectionStrategy,
        confidence_threshold: f32,
        rate_limit: RateLimitConfig,
        prompt_limits: PromptLimits,
        llm_timeout: Duration,
    ) -> DigressionResult<Self> {
        let slow_path = Arc::new(SlowPathDetector::with_settings(
            Some(llm_service),
            1000,
            3600,
            3,
            rate_limit,
            prompt_limits,
            llm_timeout,
        )?);

        Self::new(fast_path, slow_path, strategy, confidence_threshold)
    }

    /// Detect digression in a message
    pub async fn detect(
        &self,
        message: &str,
        previous_domain: Option<&str>,
    ) -> DigressionResult<DetectionResult> {
        match self.strategy {
            DetectionStrategy::FastOnly => self.detect_fast_only(message, previous_domain).await,
            DetectionStrategy::SlowOnly => self.detect_slow_only(message, previous_domain).await,
            DetectionStrategy::FastThenSlow => {
                self.detect_fast_then_slow(message, previous_domain).await
            }
            DetectionStrategy::Hybrid => self.detect_hybrid(message, previous_domain).await,
        }
    }

    /// Detect with conversation context.
    ///
    /// Runs primary detection first. If the result is `Continuation` and context
    /// history is provided, performs topic drift analysis to detect when the
    /// conversation has shifted topics even though no domain keywords changed.
    pub async fn detect_with_context(
        &self,
        message: &str,
        context: &[String],
        previous_domain: Option<&str>,
    ) -> DigressionResult<DetectionResult> {
        debug!(
            "Detecting digression with context (history size: {})",
            context.len()
        );

        let mut result = match self.strategy {
            DetectionStrategy::FastOnly => self.detect_fast_only(message, previous_domain).await?,
            DetectionStrategy::SlowOnly => {
                self.slow_path
                    .detect_with_context(message, context, previous_domain)
                    .await?
            }
            DetectionStrategy::FastThenSlow => {
                let fast_result = self.fast_path.detect(message, previous_domain).await?;
                if fast_result.confidence >= self.confidence_threshold {
                    fast_result
                } else {
                    self.slow_path
                        .detect_with_context(message, context, previous_domain)
                        .await?
                }
            }
            DetectionStrategy::Hybrid => {
                let fast_result = self.fast_path.detect(message, previous_domain).await?;
                let slow_result = self
                    .slow_path
                    .detect_with_context(message, context, previous_domain)
                    .await?;
                self.combine_results(fast_result, slow_result)
            }
        };

        // The history overlay answers two different questions, and they do not
        // need the same amount of history.
        //
        // "Is this a follow-up?" — "what about that?", "can you explain that
        // further?" — needs ONE earlier turn and nothing more. "Has the topic
        // drifted?" compares keyword sets and is only worth trusting across
        // several turns.
        //
        // Both used to be gated on `context.len() >= 2` AND on the verdict
        // already being `Continuation`, so the follow-up question was never
        // asked of a message the fast path had already called a digression —
        // which is the message it exists for. A pronoun-only sentence carries
        // whichever keyword it inherited from its neighbours, the fast path
        // scores that keyword against the previous domain, and the user gets a
        // topic change announced for "and why is that?".
        //
        // So follow-up is evaluated whenever there is any context, and it is
        // evaluated BEFORE a non-continuation verdict is returned.
        if !context.is_empty() {
            let drift_result = self.topic_drift.detect_drift(message, context);

            if drift_result.is_followup {
                if result.level == DigressionLevel::Continuation {
                    debug!("Follow-up question detected, keeping Continuation level");
                } else {
                    info!(
                        "Follow-up question detected, overriding {:?} with Continuation",
                        result.level
                    );
                    // What was overridden stays readable. A caller that wants
                    // the primary verdict back can have it, and an operator
                    // reading one result can see the overlay acted.
                    result.metadata.insert(
                        "followup_overrode_level".to_string(),
                        serde_json::json!(result.level),
                    );
                    result.metadata.insert(
                        "followup_overrode_confidence".to_string(),
                        serde_json::json!(result.confidence),
                    );
                    result.level = DigressionLevel::Continuation;
                    // The number now means confidence in the continuation, not
                    // in the verdict it replaced. Carrying the old one over
                    // would read as 0.95 sure of the opposite thing.
                    result.confidence = FOLLOWUP_OVERRIDE_CONFIDENCE;
                }
                result
                    .metadata
                    .insert("is_followup".to_string(), serde_json::Value::Bool(true));
            } else if result.level == DigressionLevel::Continuation && context.len() >= 2 {
                // Upgrading to drift stays as conservative as it was: one
                // earlier turn is a single keyword comparison, and a low score
                // against it says more about that turn than about the topic.
                if drift_result.is_drift {
                    info!(
                        "Topic drift detected (avg_similarity={:.3}), upgrading to TopicDrift",
                        drift_result.avg_similarity
                    );
                    result.level = DigressionLevel::TopicDrift;
                    result.confidence = 0.8;
                    result.metadata.insert(
                        "avg_similarity".to_string(),
                        serde_json::json!(drift_result.avg_similarity),
                    );
                }
            }
        }

        Ok(result)
    }

    async fn detect_fast_only(
        &self,
        message: &str,
        previous_domain: Option<&str>,
    ) -> DigressionResult<DetectionResult> {
        debug!("Using fast-only detection strategy");
        self.fast_path.detect(message, previous_domain).await
    }

    async fn detect_slow_only(
        &self,
        message: &str,
        previous_domain: Option<&str>,
    ) -> DigressionResult<DetectionResult> {
        debug!("Using slow-only detection strategy");
        self.slow_path.detect(message, previous_domain).await
    }

    async fn detect_fast_then_slow(
        &self,
        message: &str,
        previous_domain: Option<&str>,
    ) -> DigressionResult<DetectionResult> {
        debug!("Using fast-then-slow detection strategy");

        let fast_result = self.fast_path.detect(message, previous_domain).await?;

        if fast_result.confidence >= self.confidence_threshold {
            info!(
                "Fast-path confidence {} meets threshold {}, using fast result",
                fast_result.confidence, self.confidence_threshold
            );
            Ok(fast_result)
        } else {
            info!(
                "Fast-path confidence {} below threshold {}, falling back to slow path",
                fast_result.confidence, self.confidence_threshold
            );
            self.slow_path.detect(message, previous_domain).await
        }
    }

    async fn detect_hybrid(
        &self,
        message: &str,
        previous_domain: Option<&str>,
    ) -> DigressionResult<DetectionResult> {
        debug!("Using hybrid detection strategy");

        let fast_result = self.fast_path.detect(message, previous_domain).await?;
        let slow_result = self.slow_path.detect(message, previous_domain).await?;

        Ok(self.combine_results(fast_result, slow_result))
    }

    fn combine_results(&self, fast: DetectionResult, slow: DetectionResult) -> DetectionResult {
        let fast_weight = 0.4;
        let slow_weight = 0.6;

        let combined_score =
            fast.level.to_score() * fast_weight + slow.level.to_score() * slow_weight;
        let combined_confidence = fast.confidence * fast_weight + slow.confidence * slow_weight;

        let mut combined = DetectionResult::new(
            DigressionLevel::from_score(combined_score),
            combined_confidence,
            DetectionMethod::Hybrid,
        );
        // The slow path's domain when it names one, the fast path's otherwise.
        // Both paths used to report an absent domain as `Some("")`, so an empty
        // slow-path domain hid a real fast-path one.
        combined.detected_domain = slow.detected_domain.or(fast.detected_domain);
        combined.previous_domain = slow.previous_domain.or(fast.previous_domain);
        combined
    }
}
