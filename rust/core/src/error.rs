//! Error types for digression detection.

use std::time::Duration;
use thiserror::Error;

/// Result type for digression operations.
pub type DigressionResult<T> = Result<T, DigressionError>;

/// Errors that can occur during digression detection.
///
/// `Clone` because one failed detection can be the answer to several waiting
/// callers: the slow path runs one provider call for a prompt and hands every
/// caller of that prompt the same outcome, failure included. Every variant
/// holds an owned `String` or a `Duration`, so cloning copies a sentence.
#[derive(Debug, Clone, Error)]
pub enum DigressionError {
    /// Configuration error
    #[error("Configuration error: {0}")]
    ConfigurationError(String),

    /// LLM service error
    #[error("LLM service error: {0}")]
    LLMServiceError(String),

    /// The LLM provider answered, but not with what the prompt asked for:
    /// JSON that does not parse, or a level that is not one of the four.
    #[error("LLM response rejected: {0}")]
    LLMInvalidResponse(String),

    /// The LLM provider refused the call before starting it: it is already
    /// running as many calls as it allows. Never retried — nothing ran, and a
    /// retry after a backoff would start work later that was reported refused.
    #[error("LLM provider at capacity: {0}")]
    LLMAtCapacity(String),

    /// The LLM provider did not answer within the configured timeout.
    #[error("LLM call timed out after {0:?}")]
    LLMTimeout(Duration),

    /// Detection failed
    #[error("Detection failed: {0}")]
    DetectionFailed(String),
}

/// A string error from a provider is a failed call.
impl From<String> for DigressionError {
    fn from(message: String) -> Self {
        DigressionError::LLMServiceError(message)
    }
}

/// True for a finite number from 0 to 1, both included.
pub(crate) fn is_unit_interval(value: f32) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}

/// `value` must be a finite number from 0 to 1, both included.
pub(crate) fn require_unit_interval(name: &str, value: f32) -> DigressionResult<()> {
    if is_unit_interval(value) {
        Ok(())
    } else {
        Err(DigressionError::ConfigurationError(format!(
            "{name} must be a finite number from 0 to 1, got {value}"
        )))
    }
}

/// `value` must be a finite number of 0 or more.
pub(crate) fn require_finite_non_negative(name: &str, value: f32) -> DigressionResult<()> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(DigressionError::ConfigurationError(format!(
            "{name} must be a finite number of 0 or more, got {value}"
        )))
    }
}
