//! Topic drift detection using Jaccard keyword similarity.
//!
//! Detects when a user shifts topics within a conversation by comparing
//! the current query's keywords against recent conversation history.
//! Uses the [`FollowupDetector`] to avoid false positives on follow-up questions.

use crate::error::{require_unit_interval, DigressionError, DigressionResult};
use crate::followup::FollowupDetector;
use crate::limits::InputLimits;
use std::collections::HashSet;

/// Result of topic drift analysis.
#[derive(Debug, Clone)]
pub struct TopicDriftResult {
    /// Whether topic drift was detected
    pub is_drift: bool,
    /// Average Jaccard similarity with recent queries (0.0-1.0)
    pub avg_similarity: f32,
    /// Whether the query was identified as a follow-up question
    pub is_followup: bool,
}

/// Detector for topic drift within conversations.
///
/// Compares the current query against a window of recent queries using
/// Jaccard similarity on extracted keywords. Integrates follow-up detection
/// to prevent false positives.
pub struct TopicDriftDetector {
    /// Follow-up question detector
    followup_detector: FollowupDetector,
    /// English stop words for keyword extraction
    stop_words: HashSet<&'static str>,
    /// Similarity threshold below which drift is detected
    similarity_threshold: f32,
    /// How much input this detector reads. `max_history_messages` IS the
    /// comparison window — one field, so a caller cannot set two numbers that
    /// mean the same thing and then wonder which won.
    limits: InputLimits,
    /// Minimum keywords needed for comparison
    min_keyword_count: usize,
    /// Minimum words in a previous query to include it
    min_query_words: usize,
}

impl TopicDriftDetector {
    /// Create a new topic drift detector with default settings.
    ///
    /// Defaults: threshold=0.3, window=5, min_keywords=2, min_query_words=3
    pub fn new() -> Self {
        Self::build(0.3, 5, 2, 3)
    }

    /// Create a topic drift detector with custom configuration.
    ///
    /// Returns `ConfigurationError` when `similarity_threshold` is not a
    /// finite number from 0 to 1, or when `max_history_window` is 0 — with no
    /// history compared, drift could never be detected.
    pub fn with_config(
        similarity_threshold: f32,
        max_history_window: usize,
        min_keyword_count: usize,
        min_query_words: usize,
    ) -> DigressionResult<Self> {
        require_unit_interval("similarity_threshold", similarity_threshold)?;
        if max_history_window == 0 {
            return Err(DigressionError::ConfigurationError(
                "max_history_window must be at least 1: with 0 no history is compared \
                 and drift is never detected"
                    .to_string(),
            ));
        }
        Ok(Self::build(
            similarity_threshold,
            max_history_window,
            min_keyword_count,
            min_query_words,
        ))
    }

    /// A drift detector with the input limits stated.
    ///
    /// `limits.max_history_messages` is the comparison window, so it must be
    /// at least 1 for the same reason `with_config` requires it: with no
    /// history compared, drift can never be detected.
    pub fn with_limits(
        similarity_threshold: f32,
        limits: InputLimits,
        min_keyword_count: usize,
        min_query_words: usize,
    ) -> DigressionResult<Self> {
        require_unit_interval("similarity_threshold", similarity_threshold)?;
        limits.validate()?;
        if limits.max_history_messages == 0 {
            return Err(DigressionError::ConfigurationError(
                "max_history_messages must be at least 1: with 0 no history is compared \
                 and drift is never detected"
                    .to_string(),
            ));
        }
        Ok(Self {
            followup_detector: FollowupDetector::new(),
            stop_words: Self::default_stop_words(),
            similarity_threshold,
            limits,
            min_keyword_count,
            min_query_words,
        })
    }

    /// The input limits this detector was built with.
    pub fn limits(&self) -> InputLimits {
        self.limits
    }

    fn build(
        similarity_threshold: f32,
        max_history_window: usize,
        min_keyword_count: usize,
        min_query_words: usize,
    ) -> Self {
        Self {
            followup_detector: FollowupDetector::new(),
            stop_words: Self::default_stop_words(),
            similarity_threshold,
            limits: InputLimits::default().with_history_messages(max_history_window),
            min_keyword_count,
            min_query_words,
        }
    }

    /// Detect topic drift by comparing the current query against recent queries.
    ///
    /// Returns early with `is_drift: false` if:
    /// - The query is a follow-up question
    /// - There are not enough keywords or history to compare
    pub fn detect_drift(
        &self,
        current_query: &str,
        previous_queries: &[String],
    ) -> TopicDriftResult {
        if current_query.is_empty() || previous_queries.is_empty() {
            return TopicDriftResult {
                is_drift: false,
                avg_similarity: 0.0,
                is_followup: false,
            };
        }

        // Keyword extraction walks every byte of the query and of every entry
        // it compares. Both arrive from the caller with no bound, so both are
        // cut here: the newest history that fits, and as much of the query as
        // the limits allow.
        let current_query = self.limits.message(current_query);
        let previous_queries = self.limits.history(previous_queries);

        // Check for follow-up questions first
        if self.followup_detector.is_followup(current_query) {
            return TopicDriftResult {
                is_drift: false,
                avg_similarity: 1.0, // treat as fully similar (continuation)
                is_followup: true,
            };
        }

        let current_keywords = self.extract_keywords(current_query);
        if current_keywords.len() < self.min_keyword_count {
            return TopicDriftResult {
                is_drift: false,
                avg_similarity: 0.0,
                is_followup: false,
            };
        }

        // `limits.history` already kept only the newest entries that fit, so
        // what is left is the comparison window.
        let mut similarities = Vec::new();
        for prev_query in &previous_queries {
            let word_count = prev_query.split_whitespace().count();
            if word_count < self.min_query_words {
                continue;
            }

            let prev_keywords = self.extract_keywords(prev_query);
            if prev_keywords.len() < self.min_keyword_count {
                continue;
            }

            let similarity = Self::jaccard_similarity(&current_keywords, &prev_keywords);
            similarities.push(similarity);
        }

        if similarities.is_empty() {
            return TopicDriftResult {
                is_drift: false,
                avg_similarity: 0.0,
                is_followup: false,
            };
        }

        // Division is safe: empty check at line 121 above guarantees non-zero denominator
        let avg_similarity: f32 = similarities.iter().sum::<f32>() / similarities.len() as f32;
        let is_drift = avg_similarity < self.similarity_threshold;

        TopicDriftResult {
            is_drift,
            avg_similarity,
            is_followup: false,
        }
    }

    /// Extract meaningful keywords from text.
    ///
    /// Filters out stop words and words shorter than 3 characters.
    pub fn extract_keywords(&self, text: &str) -> HashSet<String> {
        let text_lower = text.to_lowercase();
        text_lower
            .split_whitespace()
            .filter_map(|word| {
                // Strip non-alphanumeric characters
                let cleaned: String = word.chars().filter(|c| c.is_alphanumeric()).collect();
                if cleaned.len() >= 3 && !self.stop_words.contains(cleaned.as_str()) {
                    Some(cleaned)
                } else {
                    None
                }
            })
            .collect()
    }

    /// Calculate Jaccard similarity between two keyword sets.
    ///
    /// Returns 0.0 if both sets are empty, otherwise |A ∩ B| / |A ∪ B|.
    pub fn jaccard_similarity(a: &HashSet<String>, b: &HashSet<String>) -> f32 {
        if a.is_empty() && b.is_empty() {
            return 0.0;
        }

        let intersection = a.intersection(b).count() as f32;
        let union = a.union(b).count() as f32;

        if union == 0.0 {
            0.0
        } else {
            intersection / union
        }
    }

    fn default_stop_words() -> HashSet<&'static str> {
        [
            "the", "a", "an", "of", "for", "and", "or", "in", "on", "at", "to", "is", "are", "was",
            "were", "be", "been", "being", "have", "has", "had", "do", "does", "did", "will",
            "would", "should", "could", "may", "might", "can", "i", "you", "he", "she", "it", "we",
            "they", "what", "how", "why", "when", "where", "who", "not", "but", "with", "from",
            "that", "this", "these", "those", "some", "any", "all", "each", "every", "about",
            "into", "through", "than", "then", "just", "also", "very", "more", "most", "much",
            "many",
        ]
        .into_iter()
        .collect()
    }
}

impl Default for TopicDriftDetector {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_same_topic_no_drift() {
        let detector = TopicDriftDetector::new();
        let result = detector.detect_drift(
            "How do neural networks process data?",
            &[
                "What are neural networks used for?".to_string(),
                "How do neural networks learn from data?".to_string(),
            ],
        );
        // Strong keyword overlap (neural, networks, data) — should NOT be drift
        assert!(!result.is_drift);
        assert!(result.avg_similarity > 0.3);
    }

    #[test]
    fn test_topic_drift_detected() {
        let detector = TopicDriftDetector::new();
        let result = detector.detect_drift(
            "What is the best recipe for chocolate cake?",
            &[
                "How does quantum entanglement work?".to_string(),
                "What are the principles of quantum mechanics?".to_string(),
            ],
        );
        assert!(result.is_drift);
        assert!(result.avg_similarity < 0.3);
    }

    #[test]
    fn test_followup_prevents_drift() {
        let detector = TopicDriftDetector::new();
        let result = detector.detect_drift(
            "Can you explain that further?",
            &["What is quantum mechanics?".to_string()],
        );
        assert!(!result.is_drift);
        assert!(result.is_followup);
    }

    #[test]
    fn test_empty_history() {
        let detector = TopicDriftDetector::new();
        let result = detector.detect_drift("Some query", &[]);
        assert!(!result.is_drift);
    }

    #[test]
    fn test_empty_query() {
        let detector = TopicDriftDetector::new();
        let result = detector.detect_drift("", &["What is quantum mechanics?".to_string()]);
        assert!(!result.is_drift);
    }

    #[test]
    fn test_short_query_few_keywords() {
        let detector = TopicDriftDetector::new();
        // Only one keyword after stop-word removal → skip comparison
        let result = detector.detect_drift("is it?", &["What is quantum mechanics?".to_string()]);
        assert!(!result.is_drift);
    }

    #[test]
    fn test_keyword_extraction() {
        let detector = TopicDriftDetector::new();
        let keywords =
            detector.extract_keywords("How does the neural network process data efficiently?");
        assert!(keywords.contains("neural"));
        assert!(keywords.contains("network"));
        assert!(keywords.contains("process"));
        assert!(keywords.contains("data"));
        assert!(keywords.contains("efficiently"));
        // Stop words filtered
        assert!(!keywords.contains("how"));
        assert!(!keywords.contains("does"));
        assert!(!keywords.contains("the"));
    }

    #[test]
    fn test_jaccard_identical() {
        let a: HashSet<String> = ["foo", "bar"].iter().map(|s| s.to_string()).collect();
        let b = a.clone();
        assert!((TopicDriftDetector::jaccard_similarity(&a, &b) - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_jaccard_disjoint() {
        let a: HashSet<String> = ["foo", "bar"].iter().map(|s| s.to_string()).collect();
        let b: HashSet<String> = ["baz", "qux"].iter().map(|s| s.to_string()).collect();
        assert!((TopicDriftDetector::jaccard_similarity(&a, &b)).abs() < f32::EPSILON);
    }

    #[test]
    fn test_jaccard_partial_overlap() {
        let a: HashSet<String> = ["foo", "bar", "baz"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let b: HashSet<String> = ["bar", "baz", "qux"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        // intersection=2, union=4 → 0.5
        let sim = TopicDriftDetector::jaccard_similarity(&a, &b);
        assert!((sim - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn test_history_window_limit() {
        let detector = TopicDriftDetector::with_config(0.3, 2, 2, 3).unwrap();
        // 3 queries in history but window=2, so only last 2 are used
        let result = detector.detect_drift(
            "Tell me about cooking pasta recipes",
            &[
                "Tell me about cooking pasta recipes".to_string(), // oldest - should be ignored
                "What is quantum physics theory?".to_string(),
                "How does quantum entanglement work?".to_string(),
            ],
        );
        // Only compared against quantum queries (last 2) → drift
        assert!(result.is_drift);
    }
}
