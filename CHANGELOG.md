# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.2] - 2026-12-31

- Python 3.13 and 3.14 are supported. One wheel per platform serves every Python
  from 3.12 on.
- Without an LLM, the slow path reads whole words: "distribution" holds "but" and was
  a change of topic.
- An LLM's answer in a Markdown code block is read. It was refused, and asked again.
- The rate limit gives back its permits at the configured rate, however often it is
  asked.

## [0.1.1] - 2026-12-29

The Rust core, `lisaba-digression-core`, is on crates.io. The code is that of
0.1.0, in Rust and in Python.

## [0.1.0] - 2026-12-25

The first public release.

### Features

- **Fast-path detection**: Aho-Corasick keyword matching with domain categories and configurable weights. Results cached with Moka async cache.
- **Slow-path detection**: LLM-based digression analysis with heuristic fallback, retry logic, and result caching.
- **Unified DigressionDetector**: Orchestrates fast-path and slow-path with configurable strategies (`fast_only`, `slow_only`, `fast_then_slow`, `hybrid`).
- **Topic drift detection**: Jaccard similarity-based drift detection over conversation history windows. Configurable similarity threshold, history window size, and minimum keyword count.
- **Follow-up question detection**: Regex-based pattern matching for common follow-up phrases (e.g., "Can you elaborate?", "What about...?"). Follow-ups suppress false digression signals.
- **Five digression levels**: `continuation`, `minor_shift`, `major_shift`, `complete_change`, `topic_drift`.
- **PyO3 Python bindings**: Full Python API exposing `FastPathDetector`, `TopicDriftDetector`, `DigressionDetector`, `DigressionLevel`, `DigressionResult`, and `TopicDriftResult`.
- **Stop-word filtering**: Built-in English stop-word list for keyword extraction in topic drift analysis.
- **Stemming support**: Porter stemmer integration via `rust-stemmers` for normalized keyword comparison.

### Since the internal milestone of 2026-02-13

That milestone was never published. What changed after it, several items
breaking for code written against it:

#### Added

- **An LLM provider from Python**: `DigressionDetector(llm=callable, llm_timeout_seconds=..., max_retries=...)`. The `slow_only`, `fast_then_slow` and `hybrid` strategies call it. Failures raise `LlmProviderError` or `LlmTimeoutError`, both `DigressionError`, which is a `RuntimeError`.
- **A timeout on every provider call**, 30 seconds by default (`DEFAULT_LLM_TIMEOUT`). A timed-out attempt is retried; the last one returns `DigressionError::LLMTimeout`.
- **Publication to PyPI** from the release workflow, by hand and rehearsed first (`dry_run`, on by default), with Trusted Publishing (no token). `scripts/check_distributions.py` checks the files before any upload. See `docs/RELEASING.md`.
- **Wheels PyPI accepts on every platform**: Linux wheels are built in a manylinux container, and the macOS wheel is universal2, so Intel Macs get one too.

#### Changed

- **Keywords match whole words.** `car` no longer matches "cart", the longest overlapping keyword wins, and a tie goes to the domain loaded first. A match scores only the domains that list its keyword.
- **An absent domain is `None`**, not an empty string, in the fast path, the slow path and `hybrid`. `hybrid` now falls back to the keyword domain when the LLM names none.
- **Numeric settings are checked when they are set.** `DomainCategory::new`, `DigressionDetector::new`, `with_llm_service`, `with_llm_settings`, `TopicDriftDetector::with_config` and `SlowPathDetector::with_settings` return `DigressionResult`; Python raises `ValueError`.
- **`with_settings` and `with_llm_settings` take the provider timeout** as a last argument.
- **`LlmService::generate` returns `Result<String, DigressionError>`.** A `String` converts into `LLMServiceError`, so `?` on string errors still works; an implementation that returned `Err(String)` directly needs `.into()`.
- **Cache keys are SHA-256 digests.** The fast path no longer stores the raw message; the slow path keys on the bounded prompt, so inputs that build the same prompt share one answer.
- **One runtime for the Python module**, and the GIL is released during detection. Creating a detector no longer creates threads.
- **Release wheels are built for Python 3.12 only**, matching `requires-python`.
- **The core asks tokio only for what it uses** (`rt`, `sync`, `time`, `macros`), not `full`. An application that relied on the core to turn on another tokio feature must now ask for it itself.

#### Fixed

- A provider that never answered blocked the detection forever.
- A `level` outside the four documented values became `minor_shift` and was cached. It is now `DigressionError::LLMInvalidResponse` (`LlmProviderError` in Python), retried and never cached. A reply that is not JSON uses the same variant.
- A timed-out Python callable was retried while it still ran, so calls piled up beside it. `LlmService::cancellation()` says whether a call can be cancelled and defaults to `NotCancellable`: a timeout is retried only for a provider that declares `Safe`. At most `MAX_CONCURRENT_LLM_CALLS` (64) Python callables run at once: a call beyond that is `DigressionError::LLMAtCapacity` (`LlmProviderError` in Python), refused at once and never retried, and `llm_calls_refused_at_capacity()` counts it. A callable whose caller already timed out is not started.
- A call refused at capacity spent a rate-limit permit without reaching the provider, so with no refill a burst of refusals disabled the detector. The permit is now given back.
- A `confidence` outside 0 to 1 was clamped and cached. It is now `LLMInvalidResponse`: retried, never cached.
- Release wheels are installed and tested on Linux, Windows and macOS before upload.
- The release looked for wheels and the sdist in `target/wheels`, where maturin does not write them for this repository, and only warned when it found nothing. They are now built into `dist/`, and an empty upload fails the job.
- A very high `refill_per_second` overflowed the rate limiter.

### Architecture

- `rust/core/` -- Rust core library
- `rust/python/` -- PyO3 bindings
- `python/src/` -- Python package wrapper

[Unreleased]: https://github.com/kionowo/lisaba-digression/compare/v0.1.2...HEAD
[0.1.2]: https://github.com/kionowo/lisaba-digression/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/kionowo/lisaba-digression/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/kionowo/lisaba-digression/releases/tag/v0.1.0
