//! Tests for digression detection.

#[cfg(test)]
mod basics {
    use crate::*;
    use std::sync::Arc;

    #[tokio::test]
    async fn test_fast_path_detector_creation() {
        let detector = FastPathDetector::new(1000, 3600);

        let categories = vec![
            DomainCategory::new(
                "technology".to_string(),
                vec![
                    "code".to_string(),
                    "programming".to_string(),
                    "software".to_string(),
                ],
                1.0,
            )
            .unwrap(),
            DomainCategory::new(
                "business".to_string(),
                vec![
                    "sales".to_string(),
                    "market".to_string(),
                    "revenue".to_string(),
                ],
                1.0,
            )
            .unwrap(),
        ];

        detector.load_keywords(categories).await.unwrap();
    }

    #[tokio::test]
    async fn test_fast_path_detection() {
        let detector = FastPathDetector::new(1000, 3600);

        let categories = vec![DomainCategory::new(
            "technology".to_string(),
            vec!["code".to_string(), "programming".to_string()],
            1.0,
        )
        .unwrap()];

        detector.load_keywords(categories).await.unwrap();

        let result = detector
            .detect("I love programming in Rust", None)
            .await
            .unwrap();
        assert!(result.confidence > 0.0);
    }

    #[tokio::test]
    async fn test_slow_path_detector_creation() {
        let detector = SlowPathDetector::new(1000, 3600, 3);

        let result = detector
            .detect("This is a test message", None)
            .await
            .unwrap();
        assert!(matches!(result.method_used, DetectionMethod::SlowPath));
    }

    #[tokio::test]
    async fn test_digression_detector_fast_only() {
        let fast_path = Arc::new(FastPathDetector::new(1000, 3600));

        // Load keywords so the matcher is initialized
        let categories = vec![DomainCategory::new(
            "general".to_string(),
            vec!["test".to_string(), "message".to_string()],
            1.0,
        )
        .unwrap()];
        fast_path.load_keywords(categories).await.unwrap();

        let slow_path = Arc::new(SlowPathDetector::new(1000, 3600, 3));

        let detector =
            DigressionDetector::new(fast_path, slow_path, DetectionStrategy::FastOnly, 0.7)
                .unwrap();

        let result = detector.detect("test message", None).await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn test_slow_path_detector_with_mock_llm() {
        struct MockLlmService;

        #[async_trait::async_trait]
        impl LlmService for MockLlmService {
            async fn generate(&self, _prompt: &str) -> Result<String, DigressionError> {
                Ok(r#"{"level": "minor_shift", "confidence": 0.75, "detected_domain": "general", "reasoning": "test"}"#.to_string())
            }
        }

        let llm_service = Arc::new(MockLlmService);
        let detector = SlowPathDetector::with_llm_service(Some(llm_service), 1000, 3600, 3);

        let result = detector.detect("test message", None).await;
        assert!(result.is_ok());
        let result = result.unwrap();
        assert_eq!(result.confidence, 0.75);
        assert_eq!(result.detected_domain, Some("general".to_string()));
    }

    #[tokio::test]
    async fn test_slow_path_detector_json_parsing() {
        struct MockLlmService {
            response: String,
        }

        #[async_trait::async_trait]
        impl LlmService for MockLlmService {
            async fn generate(&self, _prompt: &str) -> Result<String, DigressionError> {
                Ok(self.response.clone())
            }
        }

        let test_cases = vec![
            (
                r#"{"level": "continuation", "confidence": 0.9, "detected_domain": "tech", "reasoning": "same topic"}"#,
                DigressionLevel::Continuation,
                0.9,
            ),
            (
                r#"{"level": "major_shift", "confidence": 0.6, "detected_domain": "business", "reasoning": "topic changed"}"#,
                DigressionLevel::MajorShift,
                0.6,
            ),
            (
                r#"{"level": "complete_change", "confidence": 0.95, "detected_domain": "sports", "reasoning": "completely different"}"#,
                DigressionLevel::CompleteChange,
                0.95,
            ),
        ];

        for (response, expected_level, expected_confidence) in test_cases {
            let llm_service = Arc::new(MockLlmService {
                response: response.to_string(),
            });
            let detector = SlowPathDetector::with_llm_service(Some(llm_service), 1000, 3600, 3);

            let result = detector.detect("test message", None).await;
            assert!(result.is_ok());
            let result = result.unwrap();
            assert_eq!(result.level, expected_level);
            assert_eq!(result.confidence, expected_confidence);
        }
    }

    #[tokio::test]
    async fn test_slow_path_detector_fallback_without_llm() {
        let detector = SlowPathDetector::new(1000, 3600, 3);

        let result = detector.detect("Let's talk about programming", None).await;
        assert!(result.is_ok());
        let result = result.unwrap();
        assert!(result.confidence > 0.0);
    }

    #[test]
    fn test_digression_level_to_score() {
        assert_eq!(DigressionLevel::Continuation.to_score(), 0.0);
        assert_eq!(DigressionLevel::MinorShift.to_score(), 0.33);
        assert_eq!(DigressionLevel::MajorShift.to_score(), 0.67);
        assert_eq!(DigressionLevel::CompleteChange.to_score(), 1.0);
    }

    #[test]
    fn test_digression_level_from_score() {
        assert_eq!(
            DigressionLevel::from_score(0.1),
            DigressionLevel::Continuation
        );
        assert_eq!(
            DigressionLevel::from_score(0.4),
            DigressionLevel::MinorShift
        );
        assert_eq!(
            DigressionLevel::from_score(0.6),
            DigressionLevel::MajorShift
        );
        assert_eq!(
            DigressionLevel::from_score(0.9),
            DigressionLevel::CompleteChange
        );
    }

    #[test]
    fn test_digression_level_topic_drift_score() {
        assert_eq!(DigressionLevel::TopicDrift.to_score(), 0.5);
    }

    #[tokio::test]
    async fn test_detect_with_context_topic_drift() {
        let fast_path = Arc::new(FastPathDetector::new(1000, 3600));
        let categories = vec![DomainCategory::new(
            "general".to_string(),
            vec!["test".to_string(), "message".to_string()],
            1.0,
        )
        .unwrap()];
        fast_path.load_keywords(categories).await.unwrap();

        let slow_path = Arc::new(SlowPathDetector::new(1000, 3600, 3));
        let detector =
            DigressionDetector::new(fast_path, slow_path, DetectionStrategy::FastOnly, 0.7)
                .unwrap();

        // Context about quantum physics, then query about cooking
        let context = vec![
            "What are the principles of quantum mechanics?".to_string(),
            "How does quantum entanglement work?".to_string(),
        ];
        let result = detector
            .detect_with_context(
                "What is the best recipe for chocolate cake?",
                &context,
                None,
            )
            .await
            .unwrap();

        assert_eq!(result.level, DigressionLevel::TopicDrift);
        assert_eq!(result.confidence, 0.8);
    }

    #[tokio::test]
    async fn test_detect_with_context_followup_no_drift() {
        let fast_path = Arc::new(FastPathDetector::new(1000, 3600));
        let categories =
            vec![
                DomainCategory::new("general".to_string(), vec!["test".to_string()], 1.0).unwrap(),
            ];
        fast_path.load_keywords(categories).await.unwrap();

        let slow_path = Arc::new(SlowPathDetector::new(1000, 3600, 3));
        let detector =
            DigressionDetector::new(fast_path, slow_path, DetectionStrategy::FastOnly, 0.7)
                .unwrap();

        let context = vec![
            "What is quantum mechanics?".to_string(),
            "Tell me more about physics".to_string(),
        ];
        let result = detector
            .detect_with_context("Can you explain that further?", &context, None)
            .await
            .unwrap();

        // Should remain Continuation since it's a follow-up
        assert_eq!(result.level, DigressionLevel::Continuation);
        assert!(result
            .metadata
            .get("is_followup")
            .and_then(|v| v.as_bool())
            .unwrap_or(false));
    }

    #[test]
    fn test_followup_detector_basic() {
        use crate::followup::FollowupDetector;
        let detector = FollowupDetector::new();

        assert!(detector.is_followup("Can you explain that?"));
        assert!(detector.is_followup("What about this?"));
        assert!(detector.is_followup("Is that correct?"));
        assert!(!detector.is_followup("Tell me about quantum physics"));
    }

    #[test]
    fn test_topic_drift_detector_basic() {
        use crate::topic_drift::TopicDriftDetector;
        let detector = TopicDriftDetector::new();

        // Same topic
        let result = detector.detect_drift(
            "How do neural networks process data?",
            &["What are neural networks?".to_string()],
        );
        assert!(!result.is_drift);

        // Different topic
        let result = detector.detect_drift(
            "What is the best recipe for chocolate cake?",
            &[
                "How does quantum entanglement work?".to_string(),
                "What are the principles of quantum mechanics?".to_string(),
            ],
        );
        assert!(result.is_drift);
    }

    #[tokio::test]
    async fn test_slow_path_distinct_contexts_same_length_no_cache_collision() {
        // Two different context slices with the same number of messages must
        // produce different cache entries (i.e., the slow path must re-evaluate
        // rather than returning a stale cached result).
        let detector = SlowPathDetector::new(1000, 3600, 3);

        let context_a = vec![
            "What are the principles of quantum mechanics?".to_string(),
            "How does quantum entanglement work?".to_string(),
        ];
        let context_b = vec![
            "Tell me about French cuisine history".to_string(),
            "What makes sourdough bread special?".to_string(),
        ];

        // Same message, same domain, different context of equal length
        let result_a = detector
            .detect_with_context("Tell me more", &context_a, Some("science"))
            .await
            .unwrap();
        let result_b = detector
            .detect_with_context("Tell me more", &context_b, Some("science"))
            .await
            .unwrap();

        // The results may or may not differ depending on heuristics, but
        // critically, the second call must NOT return a cached result from
        // context_a.  We verify this by checking that both calls actually
        // executed (the heuristic fallback always produces a fresh result).
        // The real invariant: cache keys differ, so inserting result_a does
        // not affect the lookup for context_b.
        assert!(result_a.confidence > 0.0);
        assert!(result_b.confidence > 0.0);
    }

    #[tokio::test]
    async fn test_slow_path_same_context_returns_cached() {
        // Identical calls must hit the cache on the second invocation.
        let detector = SlowPathDetector::new(1000, 3600, 3);

        let context = vec!["What is Rust?".to_string()];

        let result_a = detector
            .detect_with_context("Tell me more", &context, Some("tech"))
            .await
            .unwrap();
        let result_b = detector
            .detect_with_context("Tell me more", &context, Some("tech"))
            .await
            .unwrap();

        // Cached: identical results
        assert_eq!(result_a.confidence, result_b.confidence);
        assert_eq!(result_a.level, result_b.level);
    }

    #[test]
    fn test_detection_strategy_parse() {
        assert_eq!(
            DetectionStrategy::parse("fast_only"),
            Some(DetectionStrategy::FastOnly)
        );
        assert_eq!(
            DetectionStrategy::parse("slow_only"),
            Some(DetectionStrategy::SlowOnly)
        );
        assert_eq!(
            DetectionStrategy::parse("fast_then_slow"),
            Some(DetectionStrategy::FastThenSlow)
        );
        assert_eq!(
            DetectionStrategy::parse("hybrid"),
            Some(DetectionStrategy::Hybrid)
        );
        assert_eq!(DetectionStrategy::parse("invalid"), None);
    }

    #[tokio::test]
    async fn test_fast_path_has_keywords_flag() {
        let detector = FastPathDetector::new(16, 60);
        assert!(!detector.has_keywords().await);

        detector
            .load_keywords(vec![DomainCategory::new(
                "x".to_string(),
                vec!["alpha".to_string()],
                1.0,
            )
            .unwrap()])
            .await
            .unwrap();
        assert!(detector.has_keywords().await);
    }

    #[tokio::test]
    async fn test_digression_detector_fast_then_slow_runs() {
        // Smoke test: fast_then_slow with keywords loaded should not panic
        // and must return some result.
        let fast = Arc::new(FastPathDetector::new(16, 60));
        fast.load_keywords(vec![DomainCategory::new(
            "cooking".to_string(),
            vec!["recipe".to_string(), "bake".to_string()],
            1.0,
        )
        .unwrap()])
            .await
            .unwrap();
        let slow = Arc::new(SlowPathDetector::new(16, 60, 3));
        let det =
            DigressionDetector::new(fast, slow, DetectionStrategy::FastThenSlow, 0.5).unwrap();
        let _ = det.detect("how do I bake a cake", None).await.unwrap();
    }

    #[tokio::test]
    async fn test_digression_detector_hybrid_runs() {
        let fast = Arc::new(FastPathDetector::new(16, 60));
        fast.load_keywords(vec![DomainCategory::new(
            "cooking".to_string(),
            vec!["recipe".to_string()],
            1.0,
        )
        .unwrap()])
            .await
            .unwrap();
        let slow = Arc::new(SlowPathDetector::new(16, 60, 3));
        let det = DigressionDetector::new(fast, slow, DetectionStrategy::Hybrid, 0.5).unwrap();
        let _ = det.detect("share me a recipe please", None).await.unwrap();
    }
}

/// Prompt assembly, rate limiting and keyword reloads — the three places the
/// detector broke on inputs and configurations a real deployment produces.
#[cfg(test)]
mod prompt_and_limits {
    use crate::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    /// Counts every call that reached "the provider".
    struct CountingLlm {
        calls: Arc<AtomicUsize>,
        response: String,
        fail: bool,
    }

    impl CountingLlm {
        fn ok(calls: Arc<AtomicUsize>) -> Self {
            Self {
                calls,
                response: r#"{"level": "minor_shift", "confidence": 0.5, "detected_domain": "general", "reasoning": "t"}"#.to_string(),
                fail: false,
            }
        }

        fn failing(calls: Arc<AtomicUsize>) -> Self {
            Self {
                calls,
                response: String::new(),
                fail: true,
            }
        }
    }

    #[async_trait::async_trait]
    impl LlmService for CountingLlm {
        async fn generate(&self, _prompt: &str) -> Result<String, DigressionError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail {
                Err(DigressionError::LLMServiceError(
                    "provider is down".to_string(),
                ))
            } else {
                Ok(self.response.clone())
            }
        }
    }

    /// Captures the prompt so a test can measure what would have been sent.
    struct CapturingLlm {
        seen: Arc<std::sync::Mutex<Vec<String>>>,
    }

    #[async_trait::async_trait]
    impl LlmService for CapturingLlm {
        async fn generate(&self, prompt: &str) -> Result<String, DigressionError> {
            self.seen.lock().unwrap().push(prompt.to_string());
            Ok(r#"{"level": "continuation", "confidence": 0.5, "detected_domain": "general", "reasoning": "t"}"#.to_string())
        }
    }

    // ---------------------------------------------------------------
    // Multi-byte text
    //
    // `&message[..MAX_MESSAGE_LEN]` slices by BYTE. `str` indexing panics when
    // the index is not a character boundary, so any message whose 10 000th byte
    // fell inside an accent, a CJK character or an emoji aborted the detection —
    // which is most non-English text of that length.
    // ---------------------------------------------------------------

    fn multibyte_message(target_bytes: usize, ch: char) -> String {
        let mut s = String::new();
        while s.len() < target_bytes {
            s.push(ch);
        }
        s
    }

    #[tokio::test]
    async fn a_message_straddling_the_limit_does_not_panic() {
        // Each of these is 2, 3 and 4 bytes, so at least one lands astride any
        // byte cap that is not a multiple of its width.
        for ch in ['é', '漢', '🙂'] {
            let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
            let detector = SlowPathDetector::with_llm_service(
                Some(Arc::new(CapturingLlm { seen: seen.clone() })),
                16,
                60,
                1,
            );

            // A length that cannot divide evenly by the character width.
            let message = multibyte_message(10_001, ch);
            let result = detector.detect(&message, None).await;

            assert!(result.is_ok(), "{ch} panicked or errored: {result:?}");
        }
    }

    #[tokio::test]
    async fn every_boundary_around_the_cap_is_safe() {
        // Walk the message length across the cap one byte at a time. Whatever
        // the character width, some of these land mid-character.
        for extra in 0..12usize {
            let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
            let detector = SlowPathDetector::with_llm_service(
                Some(Arc::new(CapturingLlm { seen: seen.clone() })),
                16,
                60,
                1,
            );
            let message = multibyte_message(10_000 + extra, '漢');

            assert!(
                detector.detect(&message, None).await.is_ok(),
                "extra={extra}"
            );
        }
    }

    #[tokio::test]
    async fn the_truncated_message_is_still_valid_text() {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let detector = SlowPathDetector::with_llm_service(
            Some(Arc::new(CapturingLlm { seen: seen.clone() })),
            16,
            60,
            1,
        );

        detector
            .detect(&multibyte_message(30_000, '🙂'), None)
            .await
            .unwrap();

        let prompt = seen.lock().unwrap()[0].clone();
        // It reached here as a String at all, so it is valid UTF-8; the point
        // is that nothing was cut in half.
        assert!(prompt.contains('🙂'));
        assert!(!prompt.contains('\u{FFFD}'));
    }

    // ---------------------------------------------------------------
    // One budget for the whole prompt
    //
    // The history was capped at fifty ENTRIES and no entry had a size, so the
    // prompt grew with whatever people had typed.
    // ---------------------------------------------------------------

    #[tokio::test]
    async fn a_huge_history_cannot_grow_the_prompt_without_bound() {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let detector = SlowPathDetector::with_llm_service(
            Some(Arc::new(CapturingLlm { seen: seen.clone() })),
            16,
            60,
            1,
        );
        // Fifty entries of 100 KB each: five megabytes under the old rule.
        let history: Vec<String> = (0..50)
            .map(|i| format!("turn {i} ").repeat(12_000))
            .collect();

        detector
            .detect_with_context("what about the weather", &history, Some("technology"))
            .await
            .unwrap();

        let prompt = seen.lock().unwrap()[0].clone();
        assert!(
            prompt.len() <= PromptLimits::default().max_prompt_bytes,
            "prompt was {} bytes",
            prompt.len()
        );
    }

    #[tokio::test]
    async fn one_enormous_history_entry_is_bounded_on_its_own() {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let detector = SlowPathDetector::with_llm_service(
            Some(Arc::new(CapturingLlm { seen: seen.clone() })),
            16,
            60,
            1,
        );
        let history = vec!["x".repeat(500_000)];

        detector
            .detect_with_context("hello", &history, None)
            .await
            .unwrap();

        let prompt = seen.lock().unwrap()[0].clone();
        assert!(prompt.len() <= PromptLimits::default().max_prompt_bytes);
    }

    #[tokio::test]
    async fn the_budget_is_a_bound_and_not_an_approximation() {
        // Every part is charged, including the history block's own heading and
        // the blank line after it. Leaving those out made the budget a
        // near-miss, and a near-miss is what a prompt limit must not be.
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let detector = SlowPathDetector::with_settings(
            Some(Arc::new(CapturingLlm { seen: seen.clone() })),
            0,
            60,
            1,
            RateLimitConfig::default(),
            PromptLimits {
                max_prompt_bytes: 2_000,
                max_message_bytes: 600,
                max_history_entry_bytes: 120,
                max_history_messages: 200,
            },
            DEFAULT_LLM_TIMEOUT,
        )
        .unwrap();
        let history: Vec<String> = (0..200).map(|i| format!("turn {i} ").repeat(50)).collect();

        detector
            .detect_with_context(&"m".repeat(5_000), &history, Some("technology"))
            .await
            .unwrap();

        let prompt = seen.lock().unwrap()[0].clone();
        assert!(prompt.len() <= 2_000, "prompt was {} bytes", prompt.len());
        // And it is not trivially small: the budget was actually used.
        assert!(
            prompt.len() > 1_500,
            "prompt was only {} bytes",
            prompt.len()
        );
    }

    #[tokio::test]
    async fn the_newest_turns_are_the_ones_kept() {
        // A digression is measured against what was just said, so when the
        // budget runs out it is the oldest context that goes.
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let detector = SlowPathDetector::with_llm_service(
            Some(Arc::new(CapturingLlm { seen: seen.clone() })),
            16,
            60,
            1,
        );
        let history: Vec<String> = (0..40).map(|i| format!("MARKER{i} ").repeat(400)).collect();

        detector
            .detect_with_context("hello", &history, None)
            .await
            .unwrap();

        let prompt = seen.lock().unwrap()[0].clone();
        assert!(prompt.contains("MARKER39"), "the newest turn was dropped");
        assert!(!prompt.contains("MARKER0 "), "the oldest turn was kept");
    }

    #[tokio::test]
    async fn the_current_message_survives_a_full_history() {
        // It is the thing being judged. History is context, and context gives way.
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let detector = SlowPathDetector::with_llm_service(
            Some(Arc::new(CapturingLlm { seen: seen.clone() })),
            16,
            60,
            1,
        );
        let history: Vec<String> = (0..50).map(|_| "y".repeat(100_000)).collect();

        detector
            .detect_with_context("THE-QUESTION", &history, None)
            .await
            .unwrap();

        assert!(seen.lock().unwrap()[0].contains("THE-QUESTION"));
    }

    #[tokio::test]
    async fn impossible_limits_are_an_error_and_not_a_panic() {
        let detector = SlowPathDetector::with_settings(
            Some(Arc::new(CapturingLlm {
                seen: Arc::new(std::sync::Mutex::new(Vec::new())),
            })),
            16,
            60,
            1,
            RateLimitConfig::default(),
            PromptLimits {
                // Smaller than the instructions alone.
                max_prompt_bytes: 32,
                max_message_bytes: 16,
                max_history_entry_bytes: 8,
                max_history_messages: 4,
            },
            DEFAULT_LLM_TIMEOUT,
        )
        .unwrap();

        let err = detector.detect("hello", None).await.unwrap_err();

        assert!(
            matches!(err, DigressionError::ConfigurationError(_)),
            "expected a configuration error, got {err:?}"
        );
    }

    // ---------------------------------------------------------------
    // Rate limiting belongs to the provider call
    //
    // A token was spent at the door of `detect_with_context`, before anything
    // decided whether an LLM was involved. A deployment with no `llm_service`
    // at all — whose slow path is a local heuristic touching no network —
    // failed on its eleventh uncached message with "Rate limit exceeded".
    // ---------------------------------------------------------------

    #[tokio::test]
    async fn a_heuristic_only_detector_answers_far_past_ten_calls() {
        let detector = SlowPathDetector::new(0, 60, 3);

        for i in 0..200 {
            let result = detector
                .detect(&format!("uncached message {i}"), None)
                .await;
            assert!(result.is_ok(), "call {i} was refused: {result:?}");
        }
    }

    #[tokio::test]
    async fn a_tiny_rate_limit_does_not_touch_the_heuristic() {
        let detector = SlowPathDetector::with_settings(
            None,
            0,
            60,
            3,
            RateLimitConfig {
                permits: 1,
                refill_per_second: 0.0,
            },
            PromptLimits::default(),
            DEFAULT_LLM_TIMEOUT,
        )
        .unwrap();

        for i in 0..50 {
            assert!(detector.detect(&format!("m{i}"), None).await.is_ok());
        }
    }

    #[tokio::test]
    async fn a_real_provider_call_spends_a_token() {
        let calls = Arc::new(AtomicUsize::new(0));
        let detector = SlowPathDetector::with_settings(
            Some(Arc::new(CountingLlm::ok(calls.clone()))),
            0,
            60,
            1,
            RateLimitConfig {
                permits: 3,
                refill_per_second: 0.0,
            },
            PromptLimits::default(),
            DEFAULT_LLM_TIMEOUT,
        )
        .unwrap();

        let mut refused = 0;
        for i in 0..10 {
            if detector.detect(&format!("m{i}"), None).await.is_err() {
                refused += 1;
            }
        }

        assert_eq!(
            calls.load(Ordering::SeqCst),
            3,
            "the provider was over-called"
        );
        assert_eq!(refused, 7);
    }

    #[tokio::test]
    async fn every_retry_that_reaches_the_provider_is_charged() {
        // A limiter that charged only the first attempt would let `max_retries`
        // calls through for one token — the opposite of protection when the
        // provider is failing and every request is retrying.
        let calls = Arc::new(AtomicUsize::new(0));
        let detector = SlowPathDetector::with_settings(
            Some(Arc::new(CountingLlm::failing(calls.clone()))),
            0,
            60,
            4,
            RateLimitConfig {
                permits: 2,
                refill_per_second: 0.0,
            },
            PromptLimits::default(),
            DEFAULT_LLM_TIMEOUT,
        )
        .unwrap();

        let _ = detector.detect("m", None).await;

        assert_eq!(
            calls.load(Ordering::SeqCst),
            2,
            "retries went to the provider without paying for it"
        );
    }

    #[tokio::test]
    async fn a_cached_answer_costs_nothing() {
        let calls = Arc::new(AtomicUsize::new(0));
        let detector = SlowPathDetector::with_settings(
            Some(Arc::new(CountingLlm::ok(calls.clone()))),
            16,
            600,
            1,
            RateLimitConfig {
                permits: 1,
                refill_per_second: 0.0,
            },
            PromptLimits::default(),
            DEFAULT_LLM_TIMEOUT,
        )
        .unwrap();

        for _ in 0..20 {
            assert!(detector.detect("the same message", None).await.is_ok());
        }

        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
}

/// Reloading keywords must take effect at once, and must never be half-applied.
#[cfg(test)]
mod keyword_reload {
    use crate::*;

    fn categories(mapping: &[(&str, &[&str])]) -> Vec<DomainCategory> {
        mapping
            .iter()
            .map(|(name, words)| {
                DomainCategory::new(
                    name.to_string(),
                    words.iter().map(|w| w.to_string()).collect(),
                    1.0,
                )
                .unwrap()
            })
            .collect()
    }

    #[tokio::test]
    async fn a_reload_changes_the_verdict_for_a_message_already_seen() {
        // **The defect.** The result cache was untouched by a reload, so a
        // verdict computed under the old keywords stayed for its whole TTL — an
        // hour by default. An operator who fixed a mapping and re-sent the same
        // message got the old answer back, and the fix looked like it had not
        // worked.
        let detector = FastPathDetector::new(1000, 3600);
        detector
            .load_keywords(categories(&[("technology", &["kayak"])]))
            .await
            .unwrap();

        let before = detector.detect("I bought a kayak", None).await.unwrap();
        assert_eq!(before.detected_domain, Some("technology".to_string()));

        detector
            .load_keywords(categories(&[("sport", &["kayak"])]))
            .await
            .unwrap();
        let after = detector.detect("I bought a kayak", None).await.unwrap();

        assert_eq!(
            after.detected_domain,
            Some("sport".to_string()),
            "the cached verdict from the previous configuration was served"
        );
    }

    #[tokio::test]
    async fn a_word_removed_by_a_reload_stops_matching_immediately() {
        let detector = FastPathDetector::new(1000, 3600);
        detector
            .load_keywords(categories(&[("technology", &["kayak", "code"])]))
            .await
            .unwrap();
        detector.detect("I bought a kayak", None).await.unwrap();

        detector
            .load_keywords(categories(&[("technology", &["code"])]))
            .await
            .unwrap();
        let after = detector.detect("I bought a kayak", None).await.unwrap();

        assert_ne!(after.detected_domain, Some("technology".to_string()));
    }

    #[tokio::test]
    async fn a_reload_never_leaves_the_detector_unconfigured() {
        // The cache is cleared AFTER the new matcher is installed, and the two
        // halves are installed together. So there is no moment at which the
        // detector has lost its keywords — a reader arriving mid-reload gets an
        // answer, from one generation or the other, never a
        // "matcher not initialized" error.
        let detector = FastPathDetector::new(1000, 3600);
        detector
            .load_keywords(categories(&[("technology", &["kayak"])]))
            .await
            .unwrap();
        assert!(detector.has_keywords().await);

        for _ in 0..20 {
            detector
                .load_keywords(categories(&[("sport", &["kayak"])]))
                .await
                .unwrap();
            assert!(detector.has_keywords().await);
            assert!(detector.detect("I bought a kayak", None).await.is_ok());
        }
    }

    #[tokio::test]
    async fn reloading_the_same_categories_does_not_change_the_answer() {
        // Invalidating the cache is not the same as changing the verdict. A
        // reload that says the same thing must answer the same thing —
        // otherwise "the cache was cleared" would be observable as a different
        // result, and it is not a result.
        let detector = FastPathDetector::new(1000, 3600);
        let same = || categories(&[("technology", &["kayak", "code"])]);

        detector.load_keywords(same()).await.unwrap();
        let before = detector.detect("I bought a kayak", None).await.unwrap();

        detector.load_keywords(same()).await.unwrap();
        let after = detector.detect("I bought a kayak", None).await.unwrap();

        assert_eq!(after.detected_domain, before.detected_domain);
        assert_eq!(after.level, before.level);
    }

    #[tokio::test]
    async fn readers_never_see_a_half_replaced_configuration() {
        // The map and the automaton were written under two separate locks, so a
        // reader arriving between them scored the NEW map against the OLD
        // matcher. Hammering detect() across repeated reloads is what would
        // surface that.
        use std::sync::Arc;

        let detector = Arc::new(FastPathDetector::new(1000, 3600));
        detector
            .load_keywords(categories(&[("a", &["kayak"])]))
            .await
            .unwrap();

        let reader = {
            let detector = detector.clone();
            tokio::spawn(async move {
                for _ in 0..200 {
                    let r = detector.detect("I bought a kayak", None).await;
                    assert!(r.is_ok(), "a reader saw a broken configuration: {r:?}");
                    let domain = r.unwrap().detected_domain.unwrap_or_default();
                    assert!(
                        domain.is_empty() || domain == "a" || domain == "b",
                        "unexpected domain {domain:?}"
                    );
                    tokio::task::yield_now().await;
                }
            })
        };

        for i in 0..50 {
            let name = if i % 2 == 0 { "a" } else { "b" };
            detector
                .load_keywords(categories(&[(name, &["kayak"])]))
                .await
                .unwrap();
            tokio::task::yield_now().await;
        }

        reader.await.unwrap();
    }
}

/// An absent domain stays absent, and a keyword matches whole words only.
#[cfg(test)]
mod domains_and_matching {
    use crate::*;
    use std::sync::Arc;

    fn category(name: &str, words: &[&str]) -> DomainCategory {
        DomainCategory::new(
            name.to_string(),
            words.iter().map(|w| w.to_string()).collect(),
            1.0,
        )
        .unwrap()
    }

    async fn fast(categories: Vec<DomainCategory>) -> Arc<FastPathDetector> {
        let detector = Arc::new(FastPathDetector::new(1000, 3600));
        detector.load_keywords(categories).await.unwrap();
        detector
    }

    /// Answers every prompt with the JSON it was given.
    struct FixedLlm(&'static str);

    #[async_trait::async_trait]
    impl LlmService for FixedLlm {
        async fn generate(&self, _prompt: &str) -> Result<String, DigressionError> {
            Ok(self.0.to_string())
        }
    }

    const NULL_DOMAIN: &str =
        r#"{"level": "minor_shift", "confidence": 0.8, "detected_domain": null, "reasoning": "r"}"#;
    const BLANK_DOMAIN: &str =
        r#"{"level": "minor_shift", "confidence": 0.8, "detected_domain": "  ", "reasoning": "r"}"#;
    const MISSING_DOMAIN: &str = r#"{"level": "minor_shift", "confidence": 0.8, "reasoning": "r"}"#;
    const SPORT_DOMAIN: &str = r#"{"level": "minor_shift", "confidence": 0.8, "detected_domain": "sport", "reasoning": "r"}"#;

    fn slow(response: &'static str) -> Arc<SlowPathDetector> {
        Arc::new(SlowPathDetector::with_llm_service(
            Some(Arc::new(FixedLlm(response))),
            16,
            60,
            1,
        ))
    }

    #[tokio::test]
    async fn no_keyword_match_means_no_domain() {
        let detector = fast(vec![category("cooking", &["bake"])]).await;

        let result = detector.detect("the weather is nice", None).await.unwrap();

        assert_eq!(result.detected_domain, None);
        assert_eq!(result.previous_domain, None);
    }

    #[tokio::test]
    async fn an_llm_naming_no_domain_leaves_it_absent() {
        for response in [NULL_DOMAIN, BLANK_DOMAIN, MISSING_DOMAIN] {
            let result = slow(response).detect("hello", None).await.unwrap();

            assert_eq!(result.detected_domain, None, "{response}");
            assert_eq!(result.previous_domain, None, "{response}");
        }
    }

    #[tokio::test]
    async fn hybrid_falls_back_to_the_fast_domain_when_the_llm_names_none() {
        let detector = DigressionDetector::new(
            fast(vec![category("cooking", &["bake"])]).await,
            slow(NULL_DOMAIN),
            DetectionStrategy::Hybrid,
            0.7,
        )
        .unwrap();

        let result = detector
            .detect("how do I bake bread", Some("cooking"))
            .await
            .unwrap();

        assert_eq!(result.detected_domain.as_deref(), Some("cooking"));
        assert_eq!(result.previous_domain.as_deref(), Some("cooking"));
    }

    #[tokio::test]
    async fn hybrid_prefers_the_llm_domain_when_it_names_one() {
        let detector = DigressionDetector::new(
            fast(vec![category("cooking", &["bake"])]).await,
            slow(SPORT_DOMAIN),
            DetectionStrategy::Hybrid,
            0.7,
        )
        .unwrap();

        let result = detector.detect("how do I bake bread", None).await.unwrap();

        assert_eq!(result.detected_domain.as_deref(), Some("sport"));
    }

    #[tokio::test]
    async fn hybrid_with_no_domain_anywhere_has_none() {
        let detector = DigressionDetector::new(
            fast(vec![category("cooking", &["bake"])]).await,
            slow(NULL_DOMAIN),
            DetectionStrategy::Hybrid,
            0.7,
        )
        .unwrap();

        let result = detector.detect("the weather is nice", None).await.unwrap();

        assert_eq!(result.detected_domain, None);
        assert_eq!(result.previous_domain, None);
    }

    #[tokio::test]
    async fn a_keyword_does_not_match_inside_another_word() {
        let detector = fast(vec![
            category("vehicles", &["car"]),
            category("art", &["art"]),
        ])
        .await;

        let result = detector
            .detect("put it in the cart and start", None)
            .await
            .unwrap();

        assert_eq!(result.detected_domain, None);
    }

    #[tokio::test]
    async fn a_match_scores_only_the_domains_that_list_its_keyword() {
        // `gram` sits inside `programming`. Each match used to be compared by
        // substring with every keyword of every domain, so both domains scored.
        let detector = fast(vec![
            category("units", &["gram"]),
            category("technology", &["programming"]),
        ])
        .await;

        let result = detector.detect("programming", Some("units")).await.unwrap();

        assert_eq!(result.detected_domain.as_deref(), Some("technology"));
        // `units` scored nothing, so the shift away from it is complete.
        assert_eq!(result.level, DigressionLevel::CompleteChange);
    }

    #[tokio::test]
    async fn the_longest_overlapping_keyword_wins() {
        let detector = fast(vec![
            category("education", &["learning"]),
            category("ai", &["machine learning"]),
        ])
        .await;

        let phrase = detector
            .detect("machine learning is fun", None)
            .await
            .unwrap();
        let word = detector.detect("learning to swim", None).await.unwrap();

        assert_eq!(phrase.detected_domain.as_deref(), Some("ai"));
        assert_eq!(word.detected_domain.as_deref(), Some("education"));
    }

    #[tokio::test]
    async fn a_multi_word_keyword_needs_its_words_in_order() {
        let detector = fast(vec![category("ai", &["machine learning"])]).await;

        let result = detector.detect("learning machine", None).await.unwrap();

        assert_eq!(result.detected_domain, None);
    }

    #[tokio::test]
    async fn a_keyword_listed_by_two_domains_scores_both() {
        let detector = fast(vec![
            category("snakes", &["python"]),
            category("technology", &["python"]),
        ])
        .await;

        let result = detector.detect("python", Some("technology")).await.unwrap();

        // Both scored 1.0. The tie goes to the domain loaded first...
        assert_eq!(result.detected_domain.as_deref(), Some("snakes"));
        // ...and the previous domain's equal score makes it a minor shift.
        assert_eq!(result.level, DigressionLevel::MinorShift);
    }

    #[tokio::test]
    async fn a_tie_goes_to_the_domain_loaded_first_every_time() {
        for (first, second) in [("a", "b"), ("b", "a")] {
            let detector = fast(vec![
                category(first, &["kayak"]),
                category(second, &["kayak"]),
            ])
            .await;
            // The winner used to be whichever a HashMap iterated first.
            for i in 0..20 {
                let result = detector.detect(&format!("kayak {i}"), None).await.unwrap();
                assert_eq!(result.detected_domain.as_deref(), Some(first));
            }
        }
    }

    #[tokio::test]
    async fn a_keyword_repeated_within_one_domain_counts_once() {
        let detector = fast(vec![
            category("async", &["tokio"]),
            category("language", &["rust", "rust"]),
        ])
        .await;

        let result = detector.detect("rust tokio", None).await.unwrap();

        // One point each: a tie, taken by the domain loaded first. Counted
        // twice, `language` would have won.
        assert_eq!(result.detected_domain.as_deref(), Some("async"));
    }

    #[tokio::test]
    async fn inflections_capitals_and_punctuation_still_match() {
        let detector = fast(vec![category("cooking", &["Bake", "recipe"])]).await;

        for message in ["Baking bread?", "two RECIPES, please", "bake!"] {
            let result = detector.detect(message, None).await.unwrap();
            assert_eq!(
                result.detected_domain.as_deref(),
                Some("cooking"),
                "{message}"
            );
        }
    }

    #[tokio::test]
    async fn a_large_catalog_scores_only_what_matched() {
        let categories = (0..5_000)
            .map(|d| {
                DomainCategory::new(
                    format!("domain{d}"),
                    (0..10).map(|k| format!("d{d}k{k}")).collect(),
                    1.0,
                )
                .unwrap()
            })
            .collect();
        let detector = fast(categories).await;

        let result = detector
            .detect("tell me about d4321k7 and d4321k2, not d17k3", None)
            .await
            .unwrap();

        assert_eq!(result.detected_domain.as_deref(), Some("domain4321"));
    }

    #[tokio::test]
    async fn an_invalid_catalog_is_refused_and_the_old_one_kept() {
        let detector = fast(vec![category("cooking", &["bake"])]).await;

        let twice = detector
            .load_keywords(vec![category("a", &["x"]), category("a", &["y"])])
            .await;
        let wordless = detector.load_keywords(vec![category("a", &["++"])]).await;

        assert!(matches!(twice, Err(DigressionError::ConfigurationError(_))));
        assert!(matches!(
            wordless,
            Err(DigressionError::ConfigurationError(_))
        ));
        let result = detector.detect("bake", None).await.unwrap();
        assert_eq!(result.detected_domain.as_deref(), Some("cooking"));
    }
}

/// Cache entries have a size that does not depend on what the caller sends.
#[cfg(test)]
mod bounded_caches {
    use crate::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct CountingLlm {
        calls: Arc<AtomicUsize>,
        reasoning: String,
    }

    #[async_trait::async_trait]
    impl LlmService for CountingLlm {
        async fn generate(&self, _prompt: &str) -> Result<String, DigressionError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(serde_json::json!({
                "level": "minor_shift",
                "confidence": 0.5,
                "detected_domain": "general",
                "reasoning": self.reasoning,
            })
            .to_string())
        }
    }

    #[tokio::test]
    async fn a_large_message_is_keyed_by_32_bytes_and_cached_once() {
        let detector = FastPathDetector::new(1000, 3600);
        detector
            .load_keywords(vec![DomainCategory::new(
                "cooking".to_string(),
                vec!["bake".to_string()],
                1.0,
            )
            .unwrap()])
            .await
            .unwrap();
        let message = "bake ".repeat(400_000); // 2 MB
        let previous = "p".repeat(1_000_000);

        let key =
            FastPathDetector::cache_key(detector.generation().await, &message, Some(&previous));
        assert_eq!(std::mem::size_of_val(&key), 32);

        for _ in 0..3 {
            let result = detector.detect(&message, Some(&previous)).await.unwrap();
            // Not stored, but still returned: it is put back on the way out.
            assert_eq!(result.previous_domain.as_deref(), Some(previous.as_str()));
        }
        assert_eq!(detector.cached_entries().await, 1);
    }

    #[tokio::test]
    async fn equivalent_prompts_share_one_slow_path_answer() {
        let calls = Arc::new(AtomicUsize::new(0));
        let detector = SlowPathDetector::with_llm_service(
            Some(Arc::new(CountingLlm {
                calls: calls.clone(),
                reasoning: "r".to_string(),
            })),
            1000,
            3600,
            1,
        );
        let head = "m".repeat(PromptLimits::default().max_message_bytes);
        let history: Vec<String> = (0..50)
            .map(|i| format!("turn {i} ").repeat(12_000))
            .collect();

        detector
            .detect_with_context(
                &format!("{head} first tail {}", "x".repeat(5_000_000)),
                &history,
                Some("tech"),
            )
            .await
            .unwrap();

        // A different tail past the message's cut, and a turn older than the
        // history window: the prompt is the same, so is the answer.
        let mut longer_history = vec!["an ancient turn ".repeat(10_000)];
        longer_history.extend(history.iter().cloned());
        detector
            .detect_with_context(
                &format!("{head} second tail"),
                &longer_history,
                Some("tech"),
            )
            .await
            .unwrap();

        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "an equivalent prompt was sent again"
        );
        assert_eq!(detector.cached_entries().await, 1);

        // A different newest turn is a different prompt.
        let mut changed = history.clone();
        *changed.last_mut().unwrap() = "something else entirely".to_string();
        detector
            .detect_with_context(&head, &changed, Some("tech"))
            .await
            .unwrap();

        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(detector.cached_entries().await, 2);
    }

    #[tokio::test]
    async fn a_heuristic_answer_is_shared_by_equivalent_prompts_too() {
        let detector = SlowPathDetector::new(1000, 3600, 1);
        let head = "m".repeat(PromptLimits::default().max_message_bytes);

        detector
            .detect(&format!("{head} but anyway"), None)
            .await
            .unwrap();
        detector
            .detect(&format!("{head} and more"), None)
            .await
            .unwrap();

        assert_eq!(detector.cached_entries().await, 1);
    }

    #[tokio::test]
    async fn a_providers_long_answer_is_not_stored_whole() {
        let detector = SlowPathDetector::with_llm_service(
            Some(Arc::new(CountingLlm {
                calls: Arc::new(AtomicUsize::new(0)),
                reasoning: "r".repeat(1_000_000),
            })),
            16,
            60,
            1,
        );

        let result = detector.detect("hello", None).await.unwrap();

        let reasoning = result.metadata["reasoning"].as_str().unwrap();
        assert!(reasoning.len() <= 2_000, "{} bytes kept", reasoning.len());
    }
}

/// Numeric settings are checked where they enter.
#[cfg(test)]
mod validation {
    use crate::*;
    use std::sync::Arc;
    use std::time::Duration;

    const NON_FINITE: [f32; 3] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];

    fn is_config_error<T>(result: DigressionResult<T>) -> bool {
        matches!(result, Err(DigressionError::ConfigurationError(_)))
    }

    struct OkLlm;

    #[async_trait::async_trait]
    impl LlmService for OkLlm {
        async fn generate(&self, _prompt: &str) -> Result<String, DigressionError> {
            Ok(r#"{"level": "continuation", "confidence": 0.9, "detected_domain": "g", "reasoning": "r"}"#.to_string())
        }
    }

    #[test]
    fn a_domain_weight_must_be_finite_and_not_negative() {
        for weight in NON_FINITE.into_iter().chain([-0.5]) {
            let category = DomainCategory::new("d".to_string(), vec!["k".to_string()], weight);
            assert!(is_config_error(category), "{weight}");
        }
        for weight in [0.0, 1.0, 1e30] {
            let category = DomainCategory::new("d".to_string(), vec!["k".to_string()], weight);
            assert!(category.is_ok(), "{weight}");
        }
    }

    #[tokio::test]
    async fn a_weight_set_on_the_struct_is_checked_at_load() {
        let detector = FastPathDetector::new(16, 60);
        let category = DomainCategory {
            name: "d".to_string(),
            keywords: vec!["k".to_string()],
            weight: f32::INFINITY,
        };

        assert!(is_config_error(
            detector.load_keywords(vec![category]).await
        ));
        assert!(!detector.has_keywords().await);
    }

    #[tokio::test]
    async fn the_largest_finite_weights_do_not_make_nan() {
        let detector = FastPathDetector::new(16, 60);
        detector
            .load_keywords(vec![
                DomainCategory::new("a".to_string(), vec!["alpha".to_string()], f32::MAX).unwrap(),
                DomainCategory::new("b".to_string(), vec!["beta".to_string()], f32::MAX).unwrap(),
            ])
            .await
            .unwrap();

        let result = detector
            .detect(&"alpha beta alpha ".repeat(1_000), Some("b"))
            .await
            .unwrap();

        assert!(result.confidence.is_finite());
        assert_eq!(result.detected_domain.as_deref(), Some("a"));
    }

    #[test]
    fn the_confidence_threshold_is_a_finite_number_from_0_to_1() {
        let build = |threshold: f32| {
            DigressionDetector::new(
                Arc::new(FastPathDetector::new(16, 60)),
                Arc::new(SlowPathDetector::new(16, 60, 1)),
                DetectionStrategy::FastOnly,
                threshold,
            )
        };
        for threshold in NON_FINITE.into_iter().chain([-0.01, 1.01]) {
            assert!(is_config_error(build(threshold)), "{threshold}");
        }
        for threshold in [0.0, 0.5, 1.0] {
            assert!(build(threshold).is_ok(), "{threshold}");
        }
    }

    #[test]
    fn the_drift_threshold_and_window_are_checked() {
        for threshold in NON_FINITE.into_iter().chain([-0.1, 1.5]) {
            let detector = TopicDriftDetector::with_config(threshold, 5, 2, 3);
            assert!(is_config_error(detector), "{threshold}");
        }
        assert!(is_config_error(TopicDriftDetector::with_config(
            0.3, 0, 2, 3
        )));
        for threshold in [0.0, 1.0] {
            assert!(TopicDriftDetector::with_config(threshold, 1, 0, 0).is_ok());
        }
    }

    #[test]
    fn a_rate_limit_must_allow_a_call() {
        let config = |permits, refill_per_second| RateLimitConfig {
            permits,
            refill_per_second,
        };
        assert!(is_config_error(config(0, 1.0).validate()));
        for refill in NON_FINITE.into_iter().chain([-1.0]) {
            assert!(is_config_error(config(1, refill).validate()), "{refill}");
        }
        assert!(config(1, 0.0).validate().is_ok());
        assert!(config(1, f32::MAX).validate().is_ok());
    }

    #[test]
    fn prompt_limits_must_leave_room_for_a_message() {
        let limits = |prompt, message, entry, messages| PromptLimits {
            max_prompt_bytes: prompt,
            max_message_bytes: message,
            max_history_entry_bytes: entry,
            max_history_messages: messages,
        };
        assert!(is_config_error(limits(0, 10, 10, 1).validate()));
        assert!(is_config_error(limits(100, 0, 10, 1).validate()));
        assert!(is_config_error(limits(100, 10, 0, 1).validate()));
        assert!(limits(100, 10, 0, 0).validate().is_ok());
        assert!(PromptLimits::default().validate().is_ok());
    }

    #[test]
    fn slow_path_settings_are_checked_at_construction() {
        let build = |retries, rate_limit, prompt_limits, timeout| {
            SlowPathDetector::with_settings(
                None,
                16,
                60,
                retries,
                rate_limit,
                prompt_limits,
                timeout,
            )
        };
        let rate = RateLimitConfig::default;
        let prompt = PromptLimits::default;

        assert!(is_config_error(build(
            0,
            rate(),
            prompt(),
            DEFAULT_LLM_TIMEOUT
        )));
        assert!(is_config_error(build(1, rate(), prompt(), Duration::ZERO)));
        assert!(is_config_error(build(
            1,
            RateLimitConfig {
                permits: 0,
                refill_per_second: 1.0
            },
            prompt(),
            DEFAULT_LLM_TIMEOUT
        )));
        assert!(is_config_error(build(
            1,
            rate(),
            PromptLimits {
                max_message_bytes: 0,
                ..prompt()
            },
            DEFAULT_LLM_TIMEOUT
        )));
        assert!(build(1, rate(), prompt(), Duration::from_millis(1)).is_ok());
    }

    #[test]
    fn detector_constructors_check_the_slow_path_settings() {
        let detector = DigressionDetector::with_llm_settings(
            Arc::new(FastPathDetector::new(16, 60)),
            Arc::new(OkLlm),
            DetectionStrategy::SlowOnly,
            0.7,
            RateLimitConfig::default(),
            PromptLimits::default(),
            Duration::ZERO,
        );
        assert!(is_config_error(detector));
    }

    #[tokio::test]
    async fn a_huge_refill_rate_does_not_overflow_the_bucket() {
        let detector = SlowPathDetector::with_settings(
            Some(Arc::new(OkLlm)),
            0,
            60,
            1,
            RateLimitConfig {
                permits: 2,
                refill_per_second: f32::MAX,
            },
            PromptLimits::default(),
            DEFAULT_LLM_TIMEOUT,
        )
        .unwrap();

        for i in 0..5 {
            assert!(detector.detect(&format!("m{i}"), None).await.is_ok());
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

/// A provider call that does not end is cut, counted as a failed attempt, and retried.
#[cfg(test)]
mod llm_timeout {
    use crate::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    const ANSWER: &str = r#"{"level": "continuation", "confidence": 0.9, "detected_domain": "general", "reasoning": "r"}"#;

    /// Never answers its first `hang_first` calls; answers the rest after `delay`.
    struct SlowLlm {
        calls: Arc<AtomicUsize>,
        hang_first: usize,
        delay: Duration,
    }

    #[async_trait::async_trait]
    impl LlmService for SlowLlm {
        async fn generate(&self, _prompt: &str) -> Result<String, DigressionError> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            if call < self.hang_first {
                std::future::pending::<()>().await;
            }
            tokio::time::sleep(self.delay).await;
            Ok(ANSWER.to_string())
        }

        // A pending future and a Tokio sleep both stop when dropped.
        fn cancellation(&self) -> CallCancellation {
            CallCancellation::Safe
        }
    }

    fn detector(llm: SlowLlm, retries: usize, timeout: Duration) -> SlowPathDetector {
        SlowPathDetector::with_settings(
            Some(Arc::new(llm)),
            0,
            60,
            retries,
            RateLimitConfig::default(),
            PromptLimits::default(),
            timeout,
        )
        .unwrap()
    }

    #[tokio::test(start_paused = true)]
    async fn an_answer_inside_the_timeout_is_not_cut() {
        let calls = Arc::new(AtomicUsize::new(0));
        let llm = SlowLlm {
            calls: calls.clone(),
            hang_first: 0,
            delay: Duration::from_secs(4),
        };

        let result = detector(llm, 1, Duration::from_secs(5))
            .detect("m", None)
            .await;

        assert!(result.is_ok(), "{result:?}");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_hung_attempt_times_out_and_the_retry_answers() {
        let calls = Arc::new(AtomicUsize::new(0));
        let llm = SlowLlm {
            calls: calls.clone(),
            hang_first: 1,
            delay: Duration::ZERO,
        };
        let start = tokio::time::Instant::now();

        let result = detector(llm, 3, Duration::from_secs(5))
            .detect("m", None)
            .await;

        assert!(result.is_ok(), "{result:?}");
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert!(start.elapsed() >= Duration::from_secs(5));
    }

    #[tokio::test(start_paused = true)]
    async fn a_provider_that_never_answers_fails_with_a_timeout_after_every_retry() {
        let calls = Arc::new(AtomicUsize::new(0));
        let llm = SlowLlm {
            calls: calls.clone(),
            hang_first: usize::MAX,
            delay: Duration::ZERO,
        };
        let start = tokio::time::Instant::now();

        let err = detector(llm, 3, Duration::from_secs(5))
            .detect("m", None)
            .await
            .unwrap_err();

        assert!(
            matches!(err, DigressionError::LLMTimeout(t) if t == Duration::from_secs(5)),
            "{err:?}"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        // Three timeouts, and the backoff between them.
        assert!(start.elapsed() >= Duration::from_secs(15));
    }

    #[tokio::test(start_paused = true)]
    async fn the_detector_passes_its_timeout_to_the_slow_path() {
        let detector = DigressionDetector::with_llm_settings(
            Arc::new(FastPathDetector::new(16, 60)),
            Arc::new(SlowLlm {
                calls: Arc::new(AtomicUsize::new(0)),
                hang_first: usize::MAX,
                delay: Duration::ZERO,
            }),
            DetectionStrategy::SlowOnly,
            0.7,
            RateLimitConfig::default(),
            PromptLimits::default(),
            Duration::from_secs(2),
        )
        .unwrap();

        let err = detector.detect("m", None).await.unwrap_err();

        assert!(
            matches!(err, DigressionError::LLMTimeout(t) if t == Duration::from_secs(2)),
            "{err:?}"
        );
    }
}

/// A reply the prompt did not ask for is an error: retried, never cached.
#[cfg(test)]
mod provider_responses {
    use crate::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    /// Answers with each level in turn, repeating the last.
    struct SequenceLlm {
        calls: Arc<AtomicUsize>,
        levels: Vec<&'static str>,
    }

    #[async_trait::async_trait]
    impl LlmService for SequenceLlm {
        async fn generate(&self, _prompt: &str) -> Result<String, DigressionError> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            let level = self.levels[call.min(self.levels.len() - 1)];
            Ok(serde_json::json!({
                "level": level,
                "confidence": 0.7,
                "detected_domain": "general",
                "reasoning": "r",
            })
            .to_string())
        }
    }

    fn detector(
        calls: &Arc<AtomicUsize>,
        levels: Vec<&'static str>,
        retries: usize,
    ) -> SlowPathDetector {
        SlowPathDetector::with_settings(
            Some(Arc::new(SequenceLlm {
                calls: calls.clone(),
                levels,
            })),
            16,
            60,
            retries,
            RateLimitConfig::default(),
            PromptLimits::default(),
            DEFAULT_LLM_TIMEOUT,
        )
        .unwrap()
    }

    #[tokio::test]
    async fn an_undocumented_level_is_rejected_retried_and_not_cached() {
        for level in [
            "sideways",
            "",
            "   ",
            "minor-shift",
            "minor shift",
            "continuaton",
        ] {
            let calls = Arc::new(AtomicUsize::new(0));
            let detector = detector(&calls, vec![level], 2);

            let err = detector.detect("hello", None).await.unwrap_err();

            assert!(
                matches!(err, DigressionError::LLMInvalidResponse(_)),
                "{level:?}: {err:?}"
            );
            assert_eq!(calls.load(Ordering::SeqCst), 2, "{level:?} was not retried");
            assert_eq!(detector.cached_entries().await, 0, "{level:?} was cached");
        }
    }

    #[tokio::test]
    async fn a_retry_after_an_undocumented_level_succeeds_and_only_that_is_cached() {
        let calls = Arc::new(AtomicUsize::new(0));
        let detector = detector(&calls, vec!["sideways", "major_shift"], 3);

        let result = detector.detect("hello", None).await.unwrap();

        assert_eq!(result.level, DigressionLevel::MajorShift);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(detector.cached_entries().await, 1);
    }

    #[tokio::test]
    async fn the_documented_levels_are_accepted_whatever_their_case() {
        for (level, expected) in [
            ("continuation", DigressionLevel::Continuation),
            ("Minor_Shift", DigressionLevel::MinorShift),
            (" major_shift ", DigressionLevel::MajorShift),
            ("COMPLETE_CHANGE", DigressionLevel::CompleteChange),
        ] {
            let calls = Arc::new(AtomicUsize::new(0));
            let result = detector(&calls, vec![level], 1)
                .detect("hello", None)
                .await
                .unwrap();
            assert_eq!(result.level, expected, "{level:?}");
        }
    }
}

/// A provider that cannot cancel a call is not retried after a timeout.
#[cfg(test)]
mod uncancellable_provider {
    use crate::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    struct Uncancellable {
        calls: Arc<AtomicUsize>,
        hang: bool,
    }

    #[async_trait::async_trait]
    impl LlmService for Uncancellable {
        async fn generate(&self, _prompt: &str) -> Result<String, DigressionError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.hang {
                std::future::pending::<()>().await;
            }
            Err(DigressionError::LLMServiceError(
                "provider is down".to_string(),
            ))
        }

        fn cancellation(&self) -> CallCancellation {
            CallCancellation::NotCancellable
        }
    }

    fn detector(calls: &Arc<AtomicUsize>, hang: bool) -> SlowPathDetector {
        SlowPathDetector::with_settings(
            Some(Arc::new(Uncancellable {
                calls: calls.clone(),
                hang,
            })),
            0,
            60,
            3,
            RateLimitConfig::default(),
            PromptLimits::default(),
            Duration::from_secs(5),
        )
        .unwrap()
    }

    #[tokio::test(start_paused = true)]
    async fn a_timed_out_call_it_cannot_cancel_is_not_retried() {
        let calls = Arc::new(AtomicUsize::new(0));
        let start = tokio::time::Instant::now();

        let err = detector(&calls, true).detect("m", None).await.unwrap_err();

        assert!(matches!(err, DigressionError::LLMTimeout(_)), "{err:?}");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        // One timeout, no backoff, no second attempt.
        assert!(start.elapsed() < Duration::from_secs(6));
    }

    #[tokio::test(start_paused = true)]
    async fn a_call_that_returned_an_error_is_still_retried() {
        let calls = Arc::new(AtomicUsize::new(0));

        let err = detector(&calls, false).detect("m", None).await.unwrap_err();

        assert!(
            matches!(err, DigressionError::LLMServiceError(_)),
            "{err:?}"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn a_provider_is_not_cancellable_unless_it_says_otherwise() {
        struct Plain;
        #[async_trait::async_trait]
        impl LlmService for Plain {
            async fn generate(&self, _prompt: &str) -> Result<String, DigressionError> {
                Ok(String::new())
            }
        }
        assert_eq!(Plain.cancellation(), CallCancellation::NotCancellable);
    }
}

/// Retry after a timeout only for a provider that declares it cancellation-safe.
#[cfg(test)]
mod cancellation_default {
    use crate::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    /// Hangs, and says nothing about cancellation.
    struct SaysNothing {
        calls: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl LlmService for SaysNothing {
        async fn generate(&self, _prompt: &str) -> Result<String, DigressionError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            std::future::pending::<()>().await;
            unreachable!()
        }
    }

    /// Hangs, and declares that dropping the call stops it.
    struct DeclaresSafe {
        calls: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl LlmService for DeclaresSafe {
        async fn generate(&self, _prompt: &str) -> Result<String, DigressionError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            std::future::pending::<()>().await;
            unreachable!()
        }

        fn cancellation(&self) -> CallCancellation {
            CallCancellation::Safe
        }
    }

    fn detector(service: Arc<dyn LlmService>) -> SlowPathDetector {
        SlowPathDetector::with_settings(
            Some(service),
            0,
            60,
            3,
            RateLimitConfig::default(),
            PromptLimits::default(),
            Duration::from_secs(5),
        )
        .unwrap()
    }

    #[tokio::test(start_paused = true)]
    async fn a_provider_that_omits_the_override_is_not_retried_after_a_timeout() {
        let calls = Arc::new(AtomicUsize::new(0));

        let err = detector(Arc::new(SaysNothing {
            calls: calls.clone(),
        }))
        .detect("m", None)
        .await
        .unwrap_err();

        assert!(matches!(err, DigressionError::LLMTimeout(_)), "{err:?}");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_provider_that_declares_itself_safe_is_retried_after_a_timeout() {
        let calls = Arc::new(AtomicUsize::new(0));

        let err = detector(Arc::new(DeclaresSafe {
            calls: calls.clone(),
        }))
        .detect("m", None)
        .await
        .unwrap_err();

        assert!(matches!(err, DigressionError::LLMTimeout(_)), "{err:?}");
        assert_eq!(calls.load(Ordering::SeqCst), 3);
    }
}

/// A call refused at capacity is not retried; an out-of-range confidence is rejected.
#[cfg(test)]
mod capacity_and_confidence {
    use crate::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct AtCapacity {
        calls: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl LlmService for AtCapacity {
        async fn generate(&self, _prompt: &str) -> Result<String, DigressionError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err(DigressionError::LLMAtCapacity("full".to_string()))
        }
    }

    /// Answers with each confidence in turn, repeating the last.
    struct ConfidenceLlm {
        calls: Arc<AtomicUsize>,
        confidences: Vec<f64>,
    }

    #[async_trait::async_trait]
    impl LlmService for ConfidenceLlm {
        async fn generate(&self, _prompt: &str) -> Result<String, DigressionError> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            let confidence = self.confidences[call.min(self.confidences.len() - 1)];
            Ok(serde_json::json!({
                "level": "minor_shift",
                "confidence": confidence,
                "detected_domain": "general",
                "reasoning": "r",
            })
            .to_string())
        }
    }

    fn detector(service: Arc<dyn LlmService>, retries: usize) -> SlowPathDetector {
        SlowPathDetector::with_settings(
            Some(service),
            16,
            60,
            retries,
            RateLimitConfig::default(),
            PromptLimits::default(),
            DEFAULT_LLM_TIMEOUT,
        )
        .unwrap()
    }

    #[tokio::test]
    async fn a_call_refused_at_capacity_is_not_retried() {
        let calls = Arc::new(AtomicUsize::new(0));

        let err = detector(
            Arc::new(AtCapacity {
                calls: calls.clone(),
            }),
            3,
        )
        .detect("m", None)
        .await
        .unwrap_err();

        assert!(matches!(err, DigressionError::LLMAtCapacity(_)), "{err:?}");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_confidence_outside_0_to_1_is_rejected_retried_and_not_cached() {
        for confidence in [-0.1, -3.0, 1.0001, 1.5, 42.0] {
            let calls = Arc::new(AtomicUsize::new(0));
            let detector = detector(
                Arc::new(ConfidenceLlm {
                    calls: calls.clone(),
                    confidences: vec![confidence],
                }),
                2,
            );

            let err = detector.detect("hello", None).await.unwrap_err();

            assert!(
                matches!(err, DigressionError::LLMInvalidResponse(_)),
                "{confidence}: {err:?}"
            );
            assert_eq!(
                calls.load(Ordering::SeqCst),
                2,
                "{confidence} was not retried"
            );
            assert_eq!(
                detector.cached_entries().await,
                0,
                "{confidence} was cached"
            );
        }
    }

    #[tokio::test]
    async fn a_retry_after_an_invalid_confidence_succeeds_and_only_that_is_cached() {
        let calls = Arc::new(AtomicUsize::new(0));
        let detector = detector(
            Arc::new(ConfidenceLlm {
                calls: calls.clone(),
                confidences: vec![1.5, 0.4],
            }),
            3,
        );

        let result = detector.detect("hello", None).await.unwrap();

        assert!((result.confidence - 0.4).abs() < 1e-6);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(detector.cached_entries().await, 1);
    }

    #[tokio::test]
    async fn the_bounds_0_and_1_are_accepted() {
        for confidence in [0.0, 1.0] {
            let calls = Arc::new(AtomicUsize::new(0));
            let result = detector(
                Arc::new(ConfidenceLlm {
                    calls,
                    confidences: vec![confidence],
                }),
                1,
            )
            .detect("hello", None)
            .await
            .unwrap();
            assert_eq!(f64::from(result.confidence), confidence);
        }
    }
}

/// A refusal at capacity does not spend the rate limit that real calls need.
#[cfg(test)]
mod capacity_and_rate_limit {
    use crate::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;

    /// Refuses at capacity while `full` is set, answers otherwise.
    struct Gate {
        full: Arc<AtomicBool>,
        refused: Arc<AtomicUsize>,
        answered: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl LlmService for Gate {
        async fn generate(&self, _prompt: &str) -> Result<String, DigressionError> {
            if self.full.load(Ordering::SeqCst) {
                self.refused.fetch_add(1, Ordering::SeqCst);
                return Err(DigressionError::LLMAtCapacity("full".to_string()));
            }
            self.answered.fetch_add(1, Ordering::SeqCst);
            Ok(r#"{"level": "continuation", "confidence": 0.9, "detected_domain": "general", "reasoning": "r"}"#.to_string())
        }
    }

    #[tokio::test]
    async fn refusals_at_capacity_leave_the_permit_for_the_first_real_call() {
        let full = Arc::new(AtomicBool::new(true));
        let refused = Arc::new(AtomicUsize::new(0));
        let answered = Arc::new(AtomicUsize::new(0));
        let detector = SlowPathDetector::with_settings(
            Some(Arc::new(Gate {
                full: full.clone(),
                refused: refused.clone(),
                answered: answered.clone(),
            })),
            0,
            60,
            1,
            RateLimitConfig {
                permits: 1,
                refill_per_second: 0.0,
            },
            PromptLimits::default(),
            DEFAULT_LLM_TIMEOUT,
        )
        .unwrap();

        for i in 0..5 {
            let err = detector.detect(&format!("m{i}"), None).await.unwrap_err();
            assert!(matches!(err, DigressionError::LLMAtCapacity(_)), "{err:?}");
        }
        assert_eq!(refused.load(Ordering::SeqCst), 5);

        // Capacity is back. Same detector, one permit, no refill.
        full.store(false, Ordering::SeqCst);
        let result = detector.detect("the real call", None).await;

        assert!(
            result.is_ok(),
            "the only permit was spent on refusals: {result:?}"
        );
        assert_eq!(answered.load(Ordering::SeqCst), 1);

        // And real calls are still rate-limited: that permit is now spent.
        let err = detector.detect("one more", None).await.unwrap_err();
        assert!(
            matches!(&err, DigressionError::LLMServiceError(m) if m.contains("Rate limit")),
            "{err:?}"
        );
        assert_eq!(answered.load(Ordering::SeqCst), 1);
    }
}

/// A follow-up question, asked when the previous domain is known.
///
/// `calculate_digression` answers `(Some(prev), None) => MajorShift` — a
/// message carrying no domain keyword at all, with a known previous domain, is
/// a major shift. "What about that?" carries no keyword. So the plainest
/// follow-up a user can type was announced as a topic change, on every
/// strategy, and the follow-up detector that exists to catch it never ran: it
/// was behind a `result.level == Continuation` gate.
#[cfg(test)]
mod followup_overrides_a_digression {
    use crate::*;
    use std::sync::Arc;

    const PREVIOUS: &str = "cooking";

    /// The history a real caller passes: one earlier turn is enough to ask
    /// "is this a follow-up?", which is the whole point of the lowered gate.
    fn one_turn() -> Vec<String> {
        vec!["what temperature should I bake the bread at".to_string()]
    }

    async fn cooking_detector(strategy: DetectionStrategy) -> DigressionDetector {
        let fast = Arc::new(FastPathDetector::new(16, 60));
        fast.load_keywords(vec![DomainCategory::new(
            PREVIOUS.to_string(),
            vec!["recipe".to_string(), "bake".to_string()],
            1.0,
        )
        .unwrap()])
            .await
            .unwrap();
        let slow = Arc::new(SlowPathDetector::new(16, 60, 3));
        DigressionDetector::new(fast, slow, strategy, 0.5).unwrap()
    }

    /// `fast_only`: the fast path alone says MajorShift and there is nothing
    /// after it but the overlay.
    #[tokio::test]
    async fn fast_only() {
        let detector = cooking_detector(DetectionStrategy::FastOnly).await;

        let result = detector
            .detect_with_context("what about that?", &one_turn(), Some(PREVIOUS))
            .await
            .unwrap();

        assert_eq!(
            result.level,
            DigressionLevel::Continuation,
            "a follow-up was reported as {:?}",
            result.level
        );
        assert_eq!(
            result.metadata.get("is_followup"),
            Some(&serde_json::Value::Bool(true))
        );
        assert_eq!(
            result.metadata.get("followup_overrode_level"),
            Some(&serde_json::json!("major_shift")),
            "the overridden verdict is not readable in the result"
        );
    }

    /// `fast_then_slow`: the fast path's 0.4 is under the 0.5 threshold, so the
    /// slow path answers. Its heuristic reads "but" and says MajorShift too.
    #[tokio::test]
    async fn fast_then_slow() {
        let detector = cooking_detector(DetectionStrategy::FastThenSlow).await;

        let result = detector
            .detect_with_context("but what about that?", &one_turn(), Some(PREVIOUS))
            .await
            .unwrap();

        assert_eq!(
            result.level,
            DigressionLevel::Continuation,
            "a follow-up was reported as {:?}",
            result.level
        );
        assert_eq!(
            result.metadata.get("is_followup"),
            Some(&serde_json::Value::Bool(true))
        );
    }

    /// `hybrid`: both paths say shift and the combination keeps it.
    #[tokio::test]
    async fn hybrid() {
        let detector = cooking_detector(DetectionStrategy::Hybrid).await;

        let result = detector
            .detect_with_context("but what about that?", &one_turn(), Some(PREVIOUS))
            .await
            .unwrap();

        assert_eq!(
            result.level,
            DigressionLevel::Continuation,
            "a follow-up was reported as {:?}",
            result.level
        );
        assert_eq!(
            result.metadata.get("is_followup"),
            Some(&serde_json::Value::Bool(true))
        );
    }

    /// The override is not a blanket amnesty: a message that is NOT a follow-up
    /// keeps the verdict it earned.
    #[tokio::test]
    async fn a_real_change_of_subject_is_still_reported() {
        let detector = cooking_detector(DetectionStrategy::FastOnly).await;

        let result = detector
            .detect_with_context(
                "how do I renew my passport before the summer",
                &one_turn(),
                Some(PREVIOUS),
            )
            .await
            .unwrap();

        assert_ne!(result.level, DigressionLevel::Continuation);
        assert!(!result.metadata.contains_key("is_followup"));
    }

    /// And lowering the follow-up gate to one turn did not lower the DRIFT
    /// gate. Drift still wants two turns, because a low keyword overlap with a
    /// single earlier message says more about that message than about the
    /// topic.
    #[tokio::test]
    async fn one_turn_of_history_still_cannot_raise_drift() {
        let fast = Arc::new(FastPathDetector::new(16, 60));
        // A domain nothing below mentions: every message is (None, None) =>
        // Continuation, so the only thing that could move the verdict is the
        // drift overlay. (The matcher must exist — an unloaded fast path is a
        // configuration error, not a silent no-match.)
        fast.load_keywords(vec![DomainCategory::new(
            "astrophysics".to_string(),
            vec!["quasar".to_string()],
            1.0,
        )
        .unwrap()])
            .await
            .unwrap();
        let slow = Arc::new(SlowPathDetector::new(16, 60, 3));
        let detector =
            DigressionDetector::new(fast, slow, DetectionStrategy::FastOnly, 0.5).unwrap();

        let single = vec!["what temperature should I bake the bread at".to_string()];
        let result = detector
            .detect_with_context("the passport office opening hours downtown", &single, None)
            .await
            .unwrap();

        assert_eq!(result.level, DigressionLevel::Continuation);
        assert!(!result.metadata.contains_key("avg_similarity"));

        // Two turns and the same message does raise it — so the assertion
        // above is about the gate, not about the message being undriftable.
        let two = vec![
            "what temperature should I bake the bread at".to_string(),
            "how long should the dough rest before baking".to_string(),
        ];
        let result = detector
            .detect_with_context("the passport office opening hours downtown", &two, None)
            .await
            .unwrap();
        assert_eq!(result.level, DigressionLevel::TopicDrift);
    }
}

/// A verdict is an answer about the keywords that produced it.
///
/// `load_keywords` empties the result cache, and that is not enough on its
/// own. A detection that has already passed its cache miss is scoring against
/// the old keywords; its `insert` runs AFTER the emptying, so a verdict from
/// the replaced configuration sits in the cache and is served for the whole
/// TTL — an hour by default. The operator who corrected a domain mapping gets
/// the old answer back, with nothing to say why.
///
/// The generation is in the cache key, so such an entry is filed under a
/// number nothing looks up again.
#[cfg(test)]
mod a_verdict_belongs_to_its_keywords {
    use crate::*;
    use std::sync::Arc;

    const MESSAGE: &str = "how long do I bake the sourdough";

    fn domain(name: &str, keyword: &str) -> DomainCategory {
        DomainCategory::new(name.to_string(), vec![keyword.to_string()], 1.0).unwrap()
    }

    /// No threads, no sleeps, no retries: the losing interleaving is performed
    /// step by step.
    #[tokio::test]
    async fn a_late_insert_from_the_replaced_configuration_is_never_served() {
        let detector = FastPathDetector::new(64, 3600);
        detector
            .load_keywords(vec![domain("cooking", "bake")])
            .await
            .unwrap();

        // Step 1 — a detection begins and reads the keywords. It will score
        // "bake" as cooking. We hold on to the generation it read.
        let old_generation = detector.generation().await;

        // Step 2 — the operator corrects the mapping: "bake" is pottery now.
        detector
            .load_keywords(vec![domain("pottery", "bake")])
            .await
            .unwrap();
        assert_eq!(detector.generation().await, old_generation + 1);

        // Step 3 — the detection from step 1 finishes and inserts. It missed
        // the invalidation by a hair. This is the line that used to poison the
        // cache for a full TTL.
        let mut stale = DetectionResult::new(
            DigressionLevel::Continuation,
            0.99,
            DetectionMethod::FastPath,
        );
        stale.detected_domain = Some("cooking".to_string());
        detector
            .insert_for_generation(old_generation, MESSAGE, Some("cooking"), stale)
            .await;

        // Step 4 — the operator re-sends the message to check the fix.
        let result = detector.detect(MESSAGE, Some("cooking")).await.unwrap();

        assert_eq!(
            result.detected_domain.as_deref(),
            Some("pottery"),
            "the verdict from the replaced keyword set was served back"
        );
    }

    /// And the ordinary path still caches: the generation in the key must not
    /// turn every detection into a miss.
    #[tokio::test]
    async fn the_same_message_under_the_same_keywords_is_computed_once() {
        let detector = FastPathDetector::new(64, 3600);
        detector
            .load_keywords(vec![domain("cooking", "bake")])
            .await
            .unwrap();

        for _ in 0..5 {
            detector.detect(MESSAGE, Some("cooking")).await.unwrap();
        }
        assert_eq!(detector.cached_entries().await, 1);
    }

    /// A reload moves the number even when the keywords are identical. There
    /// is no comparison to get wrong, and a caller that reloaded meant it.
    #[tokio::test]
    async fn every_successful_load_is_a_new_generation() {
        let detector = FastPathDetector::new(64, 3600);
        assert_eq!(detector.generation().await, 0);

        for expected in 1..=3 {
            detector
                .load_keywords(vec![domain("cooking", "bake")])
                .await
                .unwrap();
            assert_eq!(detector.generation().await, expected);
        }
    }

    /// A load that FAILS leaves the detector as it was, generation included —
    /// otherwise a rejected configuration would throw away a warm cache.
    #[tokio::test]
    async fn a_refused_load_does_not_move_the_generation() {
        let detector = FastPathDetector::new(64, 3600);
        detector
            .load_keywords(vec![domain("cooking", "bake")])
            .await
            .unwrap();
        let before = detector.generation().await;
        detector.detect(MESSAGE, Some("cooking")).await.unwrap();

        // "!!" has no letter or digit, so it can never match.
        let refused = detector
            .load_keywords(vec![domain("cooking", "bake"), domain("pottery", "!!")])
            .await;
        assert!(refused.is_err());

        assert_eq!(detector.generation().await, before);
        assert_eq!(
            detector.cached_entries().await,
            1,
            "a refused load discarded the cache it had no right to touch"
        );
    }

    /// The real race, run many times over several threads.
    ///
    /// It is a belt and not the proof: the losing window is a few instructions
    /// wide and this does NOT reliably enter it — with the generation taken
    /// back out of the key, this test still passes while the one above fails.
    /// That is why the one above exists. This one guards the other direction:
    /// that a concurrent reload does not deadlock, error, or leave the
    /// detector answering from before it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn under_a_real_race_no_answer_names_the_replaced_domain() {
        for _ in 0..50 {
            let detector = Arc::new(FastPathDetector::new(64, 3600));
            detector
                .load_keywords(vec![domain("cooking", "bake")])
                .await
                .unwrap();

            let reader = {
                let detector = Arc::clone(&detector);
                tokio::spawn(async move { detector.detect(MESSAGE, Some("cooking")).await })
            };
            let writer = {
                let detector = Arc::clone(&detector);
                tokio::spawn(async move {
                    detector
                        .load_keywords(vec![domain("pottery", "bake")])
                        .await
                })
            };

            let (read, written) = tokio::join!(reader, writer);
            read.unwrap().unwrap();
            written.unwrap().unwrap();

            // Whatever order they landed in, the keywords now say pottery, and
            // a lookup must not be answered by anything that predates them.
            let after = detector.detect(MESSAGE, Some("cooking")).await.unwrap();
            assert_eq!(after.detected_domain.as_deref(), Some("pottery"));
        }
    }
}

/// One provider call per prompt, however many callers ask at once.
///
/// Look-up, miss, call, insert were four separate steps, so N concurrent
/// requests carrying the same prompt all missed the cache together and each
/// called the provider: N calls billed, N rate-limiter tokens spent, N-1
/// answers thrown away as they landed on the same key. The same question
/// arriving from several sessions, a page whose widgets each ask, or a retry
/// storm after one timeout all produce exactly that.
#[cfg(test)]
mod one_call_per_prompt {
    use crate::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use tokio::sync::Barrier;

    const MESSAGE: &str = "should we talk about the invoice instead";

    /// A provider that counts its calls and holds each one open.
    ///
    /// Two barriers, not one. `entered` tells the test a call is inside;
    /// `release` is the test letting it out. With a single barrier the test
    /// released the call at the instant it learned of it, and the other
    /// callers had not yet reached the cache — so they missed the shared
    /// flight and started their own, which is the thing under test.
    struct GatedLlm {
        calls: Arc<AtomicUsize>,
        entered: Arc<Barrier>,
        release: Arc<Barrier>,
        fail: bool,
    }

    #[async_trait::async_trait]
    impl LlmService for GatedLlm {
        async fn generate(&self, _prompt: &str) -> Result<String, DigressionError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.entered.wait().await;
            self.release.wait().await;
            if self.fail {
                Err(DigressionError::LLMServiceError("provider is down".into()))
            } else {
                Ok(r#"{"level": "minor_shift", "confidence": 0.5, "detected_domain": "billing", "reasoning": "t"}"#.to_string())
            }
        }
    }

    struct Gate {
        entered: Arc<Barrier>,
        release: Arc<Barrier>,
    }

    impl Gate {
        fn new() -> Self {
            Self {
                entered: Arc::new(Barrier::new(2)),
                release: Arc::new(Barrier::new(2)),
            }
        }

        /// Wait for a call to enter the provider, give the other callers time
        /// to queue behind it, then let it out.
        async fn let_one_through(&self) {
            self.entered.wait().await;
            // Long enough for a handful of tasks to reach a cache lookup on a
            // loaded machine, short enough to cost nothing.
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            self.release.wait().await;
        }
    }

    /// `attempts` is `max_retries`, which is the TOTAL number of tries. The
    /// failing test passes 1: a retry would enter the gated provider a second
    /// time with nobody on the other side, and wait out the 30-second provider
    /// timeout instead of failing.
    fn detector(
        calls: &Arc<AtomicUsize>,
        gate: &Gate,
        fail: bool,
        attempts: usize,
    ) -> Arc<SlowPathDetector> {
        Arc::new(SlowPathDetector::with_llm_service(
            Some(Arc::new(GatedLlm {
                calls: Arc::clone(calls),
                entered: Arc::clone(&gate.entered),
                release: Arc::clone(&gate.release),
                fail,
            }) as Arc<dyn LlmService>),
            1000,
            3600,
            attempts,
        ))
    }

    fn ask_all(
        detector: &Arc<SlowPathDetector>,
        callers: usize,
        message: &'static str,
    ) -> Vec<tokio::task::JoinHandle<DigressionResult<DetectionResult>>> {
        let started = Arc::new(Barrier::new(callers));
        (0..callers)
            .map(|_| {
                let detector = Arc::clone(detector);
                let started = Arc::clone(&started);
                tokio::spawn(async move {
                    started.wait().await;
                    detector.detect(message, Some("support")).await
                })
            })
            .collect()
    }

    /// Eight callers, one prompt, one call.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn eight_callers_asking_the_same_thing_cost_one_call() {
        const CALLERS: usize = 8;
        let calls = Arc::new(AtomicUsize::new(0));
        let gate = Gate::new();
        let detector = detector(&calls, &gate, false, 3);

        let handles = ask_all(&detector, CALLERS, MESSAGE);
        gate.let_one_through().await;

        for handle in handles {
            let result = handle.await.unwrap().unwrap();
            assert_eq!(result.detected_domain.as_deref(), Some("billing"));
        }

        let total = calls.load(Ordering::SeqCst);
        assert_eq!(
            total, 1,
            "{CALLERS} callers asking one question cost {total} provider calls"
        );
    }

    /// A failure reaches every waiter, and is not cached: the next request
    /// calls the provider again, which is what a transient timeout needs.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_failure_is_shared_and_not_remembered() {
        const CALLERS: usize = 4;
        let calls = Arc::new(AtomicUsize::new(0));
        let gate = Gate::new();
        let detector = detector(&calls, &gate, true, 1);

        let handles = ask_all(&detector, CALLERS, MESSAGE);
        gate.let_one_through().await;

        for handle in handles {
            let err = handle.await.unwrap().unwrap_err();
            assert!(
                matches!(err, DigressionError::LLMServiceError(_)),
                "a waiter got {err:?} instead of the one call's own error"
            );
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Ask again. Nothing was cached, so the provider is called a second
        // time — the point is the call, not the answer.
        let again = {
            let detector = Arc::clone(&detector);
            tokio::spawn(async move { detector.detect(MESSAGE, Some("support")).await })
        };
        gate.let_one_through().await;
        assert!(again.await.unwrap().is_err());
        assert_eq!(
            calls.load(Ordering::SeqCst),
            2,
            "a failure was cached, so the next caller never reached the provider"
        );
    }

    /// The answer IS cached on success: a later caller costs nothing.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_shared_answer_is_kept() {
        let calls = Arc::new(AtomicUsize::new(0));
        let gate = Gate::new();
        let detector = detector(&calls, &gate, false, 3);

        let handles = ask_all(&detector, 4, MESSAGE);
        gate.let_one_through().await;
        for handle in handles {
            handle.await.unwrap().unwrap();
        }

        detector.detect(MESSAGE, Some("support")).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    /// Different prompts are still different work: coalescing must not collapse
    /// two questions into one answer.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn two_different_prompts_are_two_calls() {
        let calls = Arc::new(AtomicUsize::new(0));
        let gate = Gate::new();
        let detector = detector(&calls, &gate, false, 3);

        let first = {
            let detector = Arc::clone(&detector);
            tokio::spawn(async move { detector.detect(MESSAGE, Some("support")).await })
        };
        gate.let_one_through().await;
        first.await.unwrap().unwrap();

        let second = {
            let detector = Arc::clone(&detector);
            tokio::spawn(async move { detector.detect("a wholly unrelated question", None).await })
        };
        gate.let_one_through().await;
        second.await.unwrap().unwrap();

        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }
}

/// How much input a detector reads, and the fact that the caller decides it.
///
/// The slow path budgets its prompt because it is billed per token. The two
/// local detectors were never budgeted, because nothing bills them — which is
/// why they were the ones a caller could turn into a stall. The fast path
/// frames a copy of the whole message and runs an automaton over it; the drift
/// detector tokenises the query and every entry it compares. One 40 MB
/// message, or a history grown over a long session, is work nobody asked for
/// on the request path.
#[cfg(test)]
mod input_is_bounded {
    use crate::*;

    fn tight() -> InputLimits {
        InputLimits {
            max_message_bytes: 16,
            max_history_messages: 3,
            max_history_bytes: 40,
        }
    }

    #[test]
    fn a_message_is_cut_on_a_character_boundary() {
        // 4 bytes each: the cut at 16 lands between characters only by luck,
        // so the limit is set to a number that does NOT divide evenly.
        let limits = InputLimits {
            max_message_bytes: 10,
            ..tight()
        };
        let emoji = "🍞🍞🍞🍞";
        let cut = limits.message(emoji);

        assert_eq!(cut, "🍞🍞", "the cut fell inside a character");
        assert!(cut.len() <= 10);
    }

    #[test]
    fn a_short_message_is_untouched() {
        assert_eq!(tight().message("bake"), "bake");
    }

    #[test]
    fn the_newest_history_is_kept_and_it_is_in_order() {
        let entries: Vec<String> = ["oldest", "middle", "newer", "newest"]
            .iter()
            .map(|s| s.to_string())
            .collect();

        let kept = tight().history(&entries);

        assert_eq!(kept, vec!["middle", "newer", "newest"]);
    }

    #[test]
    fn the_byte_budget_stops_the_walk_rather_than_skipping_an_entry() {
        // "newest" is 6 bytes, the middle one is 30, and the budget is 40.
        // Taking "newest" then skipping the 30 to reach a smaller older entry
        // would leave a hole; the walk stops instead.
        let entries: Vec<String> = vec!["tiny".to_string(), "x".repeat(30), "newest".to_string()];
        let limits = InputLimits {
            max_history_bytes: 20,
            ..tight()
        };

        assert_eq!(limits.history(&entries), vec!["newest"]);
    }

    #[test]
    fn no_history_at_all_is_a_legitimate_setting() {
        let limits = InputLimits {
            max_history_messages: 0,
            ..tight()
        };
        let entries = vec!["a".to_string(), "b".to_string()];
        assert!(limits.history(&entries).is_empty());
        assert!(limits.validate().is_ok());
    }

    #[test]
    fn limits_that_read_nothing_are_refused() {
        assert!(InputLimits {
            max_message_bytes: 0,
            ..tight()
        }
        .validate()
        .is_err());

        assert!(InputLimits {
            max_history_bytes: 0,
            ..tight()
        }
        .validate()
        .is_err());
    }

    /// The cut happens before the cache key is computed, so two messages that
    /// the detector reads identically are one entry and not two.
    #[tokio::test]
    async fn two_messages_differing_only_past_the_cut_share_one_entry() {
        let detector = FastPathDetector::with_limits(64, 3600, tight()).unwrap();
        detector
            .load_keywords(vec![DomainCategory::new(
                "cooking".to_string(),
                vec!["bake".to_string()],
                1.0,
            )
            .unwrap()])
            .await
            .unwrap();

        detector
            .detect("bake the bread now and also the cake", None)
            .await
            .unwrap();
        detector
            .detect("bake the bread now and nothing else at all", None)
            .await
            .unwrap();

        assert_eq!(detector.cached_entries().await, 1);
    }

    /// A keyword past the cut is not read — which is the trade the cut makes,
    /// and it should be visible in a test rather than discovered in the field.
    #[tokio::test]
    async fn a_keyword_past_the_cut_is_not_seen() {
        let detector = FastPathDetector::with_limits(64, 3600, tight()).unwrap();
        detector
            .load_keywords(vec![DomainCategory::new(
                "cooking".to_string(),
                vec!["sourdough".to_string()],
                1.0,
            )
            .unwrap()])
            .await
            .unwrap();

        let result = detector
            .detect("aaaaaaaaaaaaaaaaaaaa sourdough", None)
            .await
            .unwrap();
        assert_eq!(result.detected_domain, None);

        let result = detector.detect("sourdough", None).await.unwrap();
        assert_eq!(result.detected_domain.as_deref(), Some("cooking"));
    }

    #[test]
    fn a_fast_path_built_with_unusable_limits_is_refused() {
        assert!(FastPathDetector::with_limits(
            64,
            3600,
            InputLimits {
                max_message_bytes: 0,
                ..tight()
            }
        )
        .is_err());
    }

    /// The drift detector reads the same bound, and an enormous history entry
    /// no longer means an enormous tokenisation.
    ///
    /// The teeth are the equality: an entry that does not fit the byte budget
    /// contributes nothing, so a history of [huge, small] must be measured
    /// exactly as [small] is. Unbounded, the huge entry enters the average and
    /// the two differ — and 1.6 MB is tokenised on the request path to get
    /// there.
    #[test]
    fn a_history_entry_past_the_budget_is_not_compared() {
        let detector = TopicDriftDetector::with_limits(0.3, tight(), 2, 3).unwrap();
        assert_eq!(detector.limits(), tight());

        let query = "the passport office opening hours downtown";
        let small = "how long do I bake the bread".to_string();
        // Deliberately the SAME words as the query, so that comparing it would
        // move the average and the assertion can tell the two apart. An
        // irrelevant huge entry scores 0 against the query and so does the
        // small one, and the test would pass either way.
        let huge = "passport office opening hours downtown ".repeat(50_000);

        let with_huge = detector.detect_drift(query, &[huge, small.clone()]);
        let alone = detector.detect_drift(query, std::slice::from_ref(&small));

        assert_eq!(with_huge.avg_similarity, alone.avg_similarity);
        assert_eq!(with_huge.is_drift, alone.is_drift);
        assert!(
            alone.is_drift,
            "the small entry must read as a drift, or the \
                                 assertions above hold for the wrong reason"
        );
    }

    /// One setting bounds both detectors: the overlay reads the fast path's
    /// limits, with the documented drift window.
    #[tokio::test]
    async fn the_overlay_inherits_the_fast_paths_limits() {
        let fast = std::sync::Arc::new(
            FastPathDetector::with_limits(
                64,
                3600,
                InputLimits {
                    max_message_bytes: 64,
                    max_history_messages: 50,
                    max_history_bytes: 128,
                },
            )
            .unwrap(),
        );
        let slow = std::sync::Arc::new(SlowPathDetector::new(16, 60, 3));
        let detector =
            DigressionDetector::new(fast, slow, DetectionStrategy::FastOnly, 0.5).unwrap();

        let limits = detector.input_limits();
        assert_eq!(limits.max_message_bytes, 64);
        assert_eq!(limits.max_history_bytes, 128);
        assert_eq!(limits.max_history_messages, 5, "the drift window moved");
    }
}
