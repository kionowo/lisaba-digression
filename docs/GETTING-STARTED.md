# Getting started

## 1. Install

Python 3.12 only.

**From PyPI** (wheels for Linux, Windows and macOS; elsewhere pip builds the
source distribution, which needs a Rust toolchain):

```bash
pip install lisaba-digression
```

**From a release.** Each GitHub release carries the same wheels. Download the
one for your platform and install it:

```bash
pip install lisaba_digression-<version>-<platform>.whl
```

**From source**, inside a virtual environment (maturin refuses to run without
one) and with a Rust toolchain:

```bash
python -m venv .venv && . .venv/bin/activate
pip install maturin
maturin develop --release
```

Check it:

```bash
python -c "import lisaba_digression; print('ok')"
```

## 2. The first detection: keywords

```python
from lisaba_digression import FastPathDetector

detector = FastPathDetector()
detector.load_keywords([
    # (domain name, keywords, weight)
    ("cooking",     ["recipe", "ingredient", "bake", "fry"], 1.0),
    ("programming", ["python", "rust", "function", "variable"], 1.0),
])

result = detector.detect("How do I bake a cake?", previous_domain="programming")
print(result.level.value)       # complete_change
print(result.confidence)        # 1.0
print(result.detected_domain)   # cooking
```

`previous_domain` is the domain the conversation was in. Without it, the same
message gives `minor_shift` with confidence `0.6`: there was nothing to move
away from.

A message with no keyword gives `detected_domain` `None`. Keywords match whole
words after lowercasing and English stemming, so `bake` matches "Baking?" but
`car` does not match "cart". The full rules are in the
[reference](REFERENCE.md#how-keywords-match).

## 3. With the conversation: follow-ups and drift

`FastPathDetector.detect()` looks at one message. To take the conversation
into account, use `DigressionDetector.detect_with_context()`:

```python
from lisaba_digression import DigressionDetector

detector = DigressionDetector(strategy="fast_only")
detector.load_keywords([("cooking", ["recipe", "bake"], 1.0)])

history = ["How do I bake a cake?", "What temperature for cookies?"]
result = detector.detect_with_context("Can you explain that further?", history, None)
print(result.level.value, result.is_followup)   # continuation True
```

With at least one earlier message, a follow-up question is a `continuation`,
even when the keywords alone said the topic changed; `followup_overrode_level`
then holds what they said. With at least two, and a `continuation` verdict, the
detector also checks for topic drift, which turns the verdict into
`topic_drift`.

## 4. Choosing a strategy

| Strategy | What it does | Needs keywords | Calls the model |
|---|---|---|---|
| `fast_only` (default) | Keywords only | yes | never |
| `fast_then_slow` | Keywords; the slow path when their confidence is below `confidence_threshold` (0.7) | yes | sometimes |
| `slow_only` | The slow path only | no | every uncached message |
| `hybrid` | Both, combined 40 % keywords / 60 % slow path | yes | every uncached message |

The "slow path" is your model when you pass one, and a rough local heuristic
when you do not.

## 5. Plugging in a model

Pass a function that takes the prompt and returns the model's reply as text:

```python
from lisaba_digression import DigressionDetector, LlmProviderError, LlmTimeoutError

def ask_model(prompt: str) -> str:
    return my_client.complete(prompt).text   # your own client

detector = DigressionDetector(
    strategy="fast_then_slow",
    llm=ask_model,
    llm_timeout_seconds=10.0,   # per attempt; default 30
)
detector.load_keywords([("cooking", ["recipe", "bake"], 1.0)])

try:
    result = detector.detect("What about the weather?", previous_domain="cooking")
    print(result.level.value, result.detected_domain, result.method_used)
    # e.g. major_shift weather slow_path
except LlmTimeoutError:
    ...   # the model did not reply in time
except LlmProviderError:
    ...   # it raised, replied with something unusable, or was refused
```

The prompt asks the model for JSON with `level`, `confidence`,
`detected_domain` and `reasoning`. A reply that does not follow it is retried,
then raised as `LlmProviderError`; it is never turned into a verdict.

Three things to know before production:

- **A reply that times out is not retried.** Python cannot stop your function,
  so it is still running; a retry would run a second call beside it.
- **At most 64 calls run at once**, across the whole process. The 65th is
  refused at once with `LlmProviderError`.
- **Your function runs on another thread.** It must be thread-safe, must not
  call the detector, and cannot be `async`.

The details are in the [reference](REFERENCE.md#llm-provider).

## 6. From Rust

```toml
[dependencies]
lisaba-digression-core = { git = "https://github.com/kionowo/lisaba-digression" }
async-trait = "0.1"
tokio = { version = "1", features = ["rt-multi-thread", "macros"] }
```

```rust
use lisaba_digression_core::{
    CallCancellation, DetectionStrategy, DigressionDetector, DigressionError, DomainCategory,
    FastPathDetector, LlmService,
};
use std::sync::Arc;

struct MyModel;

#[async_trait::async_trait]
impl LlmService for MyModel {
    async fn generate(&self, prompt: &str) -> Result<String, DigressionError> {
        // A `String` error converts into `DigressionError::LLMServiceError`,
        // so `?` works on a client that fails with a string.
        call_your_model(prompt).await.map_err(DigressionError::from)
    }

    // Declare `Safe` only if dropping this future really stops the request.
    // Without it, a timed-out call is not retried.
    fn cancellation(&self) -> CallCancellation {
        CallCancellation::Safe
    }
}

#[tokio::main]
async fn main() -> Result<(), DigressionError> {
    let fast = Arc::new(FastPathDetector::new(1000, 3600));
    fast.load_keywords(vec![DomainCategory::new(
        "cooking".to_string(),
        vec!["recipe".to_string(), "bake".to_string()],
        1.0,
    )?])
    .await?;

    let detector = DigressionDetector::with_llm_service(
        fast,
        Arc::new(MyModel),
        DetectionStrategy::FastThenSlow,
        0.7,
    )?;

    let result = detector.detect("What about the weather?", Some("cooking")).await?;
    println!("{:?} {:?}", result.level, result.detected_domain);
    Ok(())
}
```

Constructors that take numbers return a `Result`: a weight, a threshold or a
limit that cannot work is a `DigressionError::ConfigurationError` at start-up,
not a wrong answer later.
