// The crate README is the crate documentation: what crates.io shows and what
// docs.rs shows cannot drift apart, and its quick start runs as a doctest.
#![doc = include_str!("../README.md")]
//!
//! # Detection strategies
//!
//! - `FastOnly` — keyword matching only (fastest)
//! - `SlowOnly` — LLM analysis only (most accurate)
//! - `FastThenSlow` — try fast, fall back to slow if confidence is low
//! - `Hybrid` — run both, combine with 40/60 weighting

pub mod config;
pub mod detector;
pub mod error;
pub mod fast_path;
pub mod followup;
pub mod limits;
pub mod llm;
pub mod slow_path;
pub mod topic_drift;
pub mod types;

#[cfg(test)]
mod tests;

pub use config::DigressionConfig;
pub use detector::{DetectionStrategy, DigressionDetector};
pub use error::{DigressionError, DigressionResult};
pub use fast_path::FastPathDetector;
pub use followup::FollowupDetector;
pub use limits::{truncate_on_char_boundary, InputLimits};
pub use llm::{CallCancellation, LlmService};
pub use slow_path::{PromptLimits, RateLimitConfig, SlowPathDetector, DEFAULT_LLM_TIMEOUT};
pub use topic_drift::{TopicDriftDetector, TopicDriftResult};
pub use types::{DetectionMethod, DetectionResult, DigressionLevel, DomainCategory};
