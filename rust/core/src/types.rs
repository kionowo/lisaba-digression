//! Core types for digression detection.

use crate::error::{require_finite_non_negative, DigressionResult};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Level of digression detected in conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DigressionLevel {
    /// Conversation continues on the same topic
    Continuation,
    /// Minor shift in topic, still related
    MinorShift,
    /// Major shift in topic, loosely related
    MajorShift,
    /// Complete change to unrelated topic
    CompleteChange,
    /// Topic drift detected via conversation history analysis
    TopicDrift,
}

impl DigressionLevel {
    /// Convert to numeric score (0.0 = continuation, 1.0 = complete change)
    pub fn to_score(&self) -> f32 {
        match self {
            DigressionLevel::Continuation => 0.0,
            DigressionLevel::MinorShift => 0.33,
            DigressionLevel::MajorShift => 0.67,
            DigressionLevel::CompleteChange => 1.0,
            DigressionLevel::TopicDrift => 0.5,
        }
    }

    /// Create from numeric score
    pub fn from_score(score: f32) -> Self {
        if score < 0.25 {
            DigressionLevel::Continuation
        } else if score < 0.5 {
            DigressionLevel::MinorShift
        } else if score < 0.75 {
            DigressionLevel::MajorShift
        } else {
            DigressionLevel::CompleteChange
        }
    }
}

/// Method used for digression detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetectionMethod {
    /// Fast keyword-based detection
    FastPath,
    /// Slow LLM-based detection
    SlowPath,
    /// Combination of both methods
    Hybrid,
}

/// Result of digression detection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionResult {
    /// Level of digression detected
    pub level: DigressionLevel,
    /// Confidence score (0.0 to 1.0)
    pub confidence: f32,
    /// Detected domain in current message
    pub detected_domain: Option<String>,
    /// Previous domain in conversation
    pub previous_domain: Option<String>,
    /// Method used for detection
    pub method_used: DetectionMethod,
    /// Additional metadata
    pub metadata: HashMap<String, serde_json::Value>,
}

impl DetectionResult {
    /// Create a new detection result
    pub fn new(level: DigressionLevel, confidence: f32, method_used: DetectionMethod) -> Self {
        Self {
            level,
            confidence: confidence.clamp(0.0, 1.0),
            detected_domain: None,
            previous_domain: None,
            method_used,
            metadata: HashMap::new(),
        }
    }

    /// Builder pattern for setting detected domain
    pub fn with_detected_domain(mut self, domain: String) -> Self {
        self.detected_domain = Some(domain);
        self
    }

    /// Builder pattern for setting previous domain
    pub fn with_previous_domain(mut self, domain: String) -> Self {
        self.previous_domain = Some(domain);
        self
    }

    /// Builder pattern for adding metadata
    pub fn with_metadata(mut self, key: String, value: serde_json::Value) -> Self {
        self.metadata.insert(key, value);
        self
    }
}

/// Domain category with keywords and weight.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DomainCategory {
    /// Domain name
    pub name: String,
    /// Keywords associated with this domain
    pub keywords: Vec<String>,
    /// Weight for scoring (higher = more important). A finite number of 0 or more.
    pub weight: f32,
}

impl DomainCategory {
    /// Create a new domain category.
    ///
    /// Returns `ConfigurationError` when `weight` is not a finite number of 0
    /// or more. A negative weight used to be raised to 0 without a word, and an
    /// infinite one passed through and turned every normalised score into NaN.
    pub fn new(name: String, keywords: Vec<String>, weight: f32) -> DigressionResult<Self> {
        let category = Self {
            name,
            keywords,
            weight,
        };
        category.validate()?;
        Ok(category)
    }

    /// Check a category the way `new` does. The fields are public, so a
    /// category built as a struct literal is checked again where it is loaded.
    pub fn validate(&self) -> DigressionResult<()> {
        require_finite_non_negative(&format!("weight of domain {:?}", self.name), self.weight)
    }
}
