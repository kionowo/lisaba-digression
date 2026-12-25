//! Configuration for digression detection.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Configuration for digression detection.
// Reserved for future file-based configuration loading
#[allow(dead_code)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DigressionConfig {
    /// Enable fast-path detection
    pub fast_path_enabled: bool,
    /// Enable slow-path detection
    pub slow_path_enabled: bool,
    /// Detection strategy to use
    pub strategy: String,
    /// Confidence threshold for fast-path fallback
    pub confidence_threshold: f32,
    /// Path to keyword configuration file
    pub keyword_file_path: Option<PathBuf>,
    /// Cache TTL in seconds
    pub cache_ttl_seconds: u64,
    /// Maximum cache size
    pub max_cache_size: usize,
}

impl Default for DigressionConfig {
    fn default() -> Self {
        Self {
            fast_path_enabled: true,
            slow_path_enabled: true,
            strategy: "fast_then_slow".to_string(),
            confidence_threshold: 0.7,
            keyword_file_path: None,
            cache_ttl_seconds: 3600,
            max_cache_size: 10000,
        }
    }
}
