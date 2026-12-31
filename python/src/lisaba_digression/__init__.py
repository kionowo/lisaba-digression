"""Tells whether a message stays on the conversation's topic. The core is Rust:
- Fast path: Aho-Corasick keyword matching (~microseconds)
- Slow path: LLM analysis through a Python callable, or a local heuristic
- Caching and rate limiting built-in
"""

from .lisaba_digression import (
    MAX_CONCURRENT_LLM_CALLS,
    DigressionDetector,
    DigressionError,
    DigressionLevel,
    DigressionResult,
    FastPathDetector,
    LlmProviderError,
    LlmTimeoutError,
    TopicDriftDetector,
    TopicDriftResult,
    llm_calls_refused_at_capacity,
)

__all__ = [
    "MAX_CONCURRENT_LLM_CALLS",
    "DigressionDetector",
    "DigressionError",
    "DigressionLevel",
    "DigressionResult",
    "FastPathDetector",
    "LlmProviderError",
    "LlmTimeoutError",
    "TopicDriftDetector",
    "TopicDriftResult",
    "llm_calls_refused_at_capacity",
]
