//! Follow-up question detection to prevent false digression positives.
//!
//! Detects when a user's message is a continuation/follow-up to the previous
//! conversation rather than a topic shift. This prevents the digression detector
//! from flagging questions like "Can you explain that further?" as topic drift.

use regex::Regex;

/// Detector for follow-up questions in conversation.
///
/// Uses compiled regex patterns to identify common follow-up question forms
/// and pronoun-heavy short queries that reference prior context.
pub struct FollowupDetector {
    /// Compiled follow-up patterns (matched against lowercased query)
    patterns: Vec<Regex>,
    /// Compiled pronoun patterns for short query check
    pronouns: Vec<Regex>,
    /// Maximum word count for pronoun-based detection
    short_query_threshold: usize,
}

impl FollowupDetector {
    /// Create a new follow-up detector with default patterns.
    pub fn new() -> Self {
        Self::with_threshold(8)
    }

    /// Create a new follow-up detector with a custom short query threshold.
    pub fn with_threshold(short_query_threshold: usize) -> Self {
        // Common follow-up question patterns
        let pattern_strs = [
            r"^(can|could|would) you (explain|clarify|elaborate)",
            r"^(is|are|was|were) (that|this|it|they)",
            r"^(how|why|when|where) (does|do|did) (that|this|it)",
            r"^what (about|if)",
            r"^(give|show|tell) me (more|an example)",
        ];

        // SAFETY: These patterns are compile-time constants and validated by tests
        let patterns = pattern_strs
            .iter()
            .map(|p| Regex::new(p).expect("Invalid followup pattern regex"))
            .collect();

        // Pronouns that reference prior context
        let pronoun_strs = [r"\bthat\b", r"\bthis\b", r"\bit\b", r"\bthey\b"];

        // SAFETY: These patterns are compile-time constants and validated by tests
        let pronouns = pronoun_strs
            .iter()
            .map(|p| Regex::new(p).expect("Invalid pronoun regex"))
            .collect();

        Self {
            patterns,
            pronouns,
            short_query_threshold,
        }
    }

    /// Check if a query is a follow-up question.
    ///
    /// Returns `true` if the query matches common follow-up patterns or
    /// is a short query containing context-referencing pronouns.
    pub fn is_followup(&self, query: &str) -> bool {
        if query.is_empty() {
            return false;
        }

        let query_lower = query.to_lowercase();

        // Check explicit follow-up patterns
        for pattern in &self.patterns {
            if pattern.is_match(&query_lower) {
                return true;
            }
        }

        // Check pronouns in short queries
        let word_count = query_lower.split_whitespace().count();
        if word_count <= self.short_query_threshold {
            for pronoun in &self.pronouns {
                if pronoun.is_match(&query_lower) {
                    return true;
                }
            }
        }

        false
    }
}

impl Default for FollowupDetector {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_followup_explain_pattern() {
        let detector = FollowupDetector::new();
        assert!(detector.is_followup("Can you explain that further?"));
        assert!(detector.is_followup("could you clarify"));
        assert!(detector.is_followup("Would you elaborate on that?"));
    }

    #[test]
    fn test_followup_is_are_pattern() {
        let detector = FollowupDetector::new();
        assert!(detector.is_followup("Is that correct?"));
        assert!(detector.is_followup("Are they related?"));
        assert!(detector.is_followup("Was this always the case?"));
    }

    #[test]
    fn test_followup_how_why_pattern() {
        let detector = FollowupDetector::new();
        assert!(detector.is_followup("How does that work?"));
        assert!(detector.is_followup("Why did this happen?"));
        assert!(detector.is_followup("Where does it come from?"));
    }

    #[test]
    fn test_followup_what_about_pattern() {
        let detector = FollowupDetector::new();
        assert!(detector.is_followup("What about performance?"));
        assert!(detector.is_followup("What if we change the approach?"));
    }

    #[test]
    fn test_followup_give_show_pattern() {
        let detector = FollowupDetector::new();
        assert!(detector.is_followup("Give me more details"));
        assert!(detector.is_followup("Show me an example"));
        assert!(detector.is_followup("Tell me more about it"));
    }

    #[test]
    fn test_pronoun_in_short_query() {
        let detector = FollowupDetector::new();
        assert!(detector.is_followup("Tell me about that"));
        assert!(detector.is_followup("And this?"));
        assert!(detector.is_followup("Why is it broken?"));
    }

    #[test]
    fn test_pronoun_in_long_query_ignored() {
        let detector = FollowupDetector::new();
        // 9+ words with a pronoun — should NOT be detected as followup
        // (unless it matches a pattern)
        assert!(!detector.is_followup(
            "I want to learn about machine learning algorithms and how they process data in production"
        ));
    }

    #[test]
    fn test_not_followup() {
        let detector = FollowupDetector::new();
        assert!(!detector.is_followup("Tell me about quantum physics"));
        assert!(!detector.is_followup("How do neural networks learn?"));
        assert!(
            !detector.is_followup("What are the best practices for microservices architecture?")
        );
    }

    #[test]
    fn test_empty_query() {
        let detector = FollowupDetector::new();
        assert!(!detector.is_followup(""));
    }
}
