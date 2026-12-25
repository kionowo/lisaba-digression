//! LLM service trait for slow-path detection.
//!
//! Consumers provide their own LLM implementation by implementing this trait.

use crate::error::DigressionError;
use async_trait::async_trait;

/// Whether dropping a `generate` future stops the provider's work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallCancellation {
    /// Dropping the future stops the work. A timed-out attempt is over, so a
    /// retry does not run beside it.
    ///
    /// Declare this only when it is guaranteed: the request is owned by the
    /// future and aborted when the future is dropped — an async HTTP client
    /// whose connection closes on drop, for instance. Work handed to a thread,
    /// a queue or another process keeps running and is not `Safe`.
    Safe,
    /// The work goes on after the future is dropped — a synchronous Python
    /// callable cannot be interrupted. A timed-out attempt may still be
    /// running, so it is not retried.
    NotCancellable,
}

/// Minimal LLM service trait for digression detection.
///
/// Implement it over your model's client to give the slow path an LLM.
//
// `double_must_use` is raised by the code `async_trait` generates — a
// `#[must_use]` on a method whose boxed future is already must-use — and
// clippy 1.99 made it an error under `-D warnings`. Nothing here to change;
// the allowance names the macro's output, not ours.
#[allow(clippy::double_must_use)]
#[async_trait]
pub trait LlmService: Send + Sync {
    /// Generate a text response from a prompt.
    ///
    /// Return `DigressionError::LLMServiceError` for a failed call (a
    /// `String` converts into it, so `?` works on string errors) and
    /// `DigressionError::LLMAtCapacity` for a call refused before it started;
    /// the latter is never retried, and the rate-limit permit taken for it is
    /// given back. Return it only when no provider work began.
    async fn generate(&self, prompt: &str) -> Result<String, DigressionError>;

    /// Whether a dropped `generate` future stops the call.
    ///
    /// **`NotCancellable` unless an implementation says otherwise.** A timeout
    /// on such a provider is not retried, because the timed-out call may still
    /// be running and a retry would run a second one beside it. The default
    /// was `Safe`, which gave every provider that did not think about it
    /// overlapping retries. Override with `Safe` only when the guarantee
    /// described on [`CallCancellation::Safe`] holds.
    fn cancellation(&self) -> CallCancellation {
        CallCancellation::NotCancellable
    }
}
