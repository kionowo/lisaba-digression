# lisaba-digression-core

Tells whether a new message in a conversation stays on its topic or moves to
another one.

- **Keywords, in microseconds.** You give each domain a list of keywords; a
  message is scored against them (Aho-Corasick, whole words, English stemming).
- **An LLM, when keywords are not enough.** You implement [`LlmService`] for
  your model. Each call has a timeout, retries and a rate limit.
- **Drift and follow-ups.** A slow change of subject across the last few
  messages is caught; "can you explain that further?" is not a digression.

The same engine is available to Python as the `lisaba-digression` package.

## Quick start

```toml
[dependencies]
lisaba-digression-core = { git = "https://github.com/kionowo/lisaba-digression" }
tokio = { version = "1", features = ["rt-multi-thread", "macros"] }
```

```rust
use lisaba_digression_core::{DigressionError, DigressionLevel, DomainCategory, FastPathDetector};

#[tokio::main]
async fn main() -> Result<(), DigressionError> {
    // At most 1000 cached answers, each kept for an hour.
    let detector = FastPathDetector::new(1000, 3600);
    detector
        .load_keywords(vec![
            DomainCategory::new("cooking".into(), vec!["recipe".into(), "bake".into()], 1.0)?,
            DomainCategory::new("programming".into(), vec!["python".into(), "rust".into()], 1.0)?,
        ])
        .await?;

    let result = detector.detect("How do I bake a cake?", Some("programming")).await?;
    assert_eq!(result.level, DigressionLevel::CompleteChange);
    assert_eq!(result.detected_domain.as_deref(), Some("cooking"));
    Ok(())
}
```

To combine keywords with your model, choose a [`DetectionStrategy`] and build
a [`DigressionDetector`] with [`DigressionDetector::with_llm_service`].
[Getting started](https://github.com/kionowo/lisaba-digression/blob/main/docs/GETTING-STARTED.md#6-from-rust)
has the full example, and the
[reference](https://github.com/kionowo/lisaba-digression/blob/main/docs/REFERENCE.md)
every parameter, error and limit.

## Minimum supported Rust version

1.85.

## License

Apache License 2.0 — see
[LICENSE](https://github.com/kionowo/lisaba-digression/blob/main/LICENSE) and
[NOTICE](https://github.com/kionowo/lisaba-digression/blob/main/NOTICE).
