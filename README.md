# lisaba-digression

Tells whether a new message in a conversation stays on its topic or moves to
another one. The core is Rust
([`lisaba-digression-core`](rust/core/README.md)); the Python package wraps it.

- **Keywords, in microseconds.** You give each domain a list of keywords; a
  message is scored against them.
- **An LLM, when keywords are not enough.** You pass a Python function that
  calls your model. Each call has a timeout, retries and a rate limit.
- **Drift and follow-ups.** A slow change of subject across the last few
  messages is caught; "can you explain that further?" is not a digression.

```python
from lisaba_digression import FastPathDetector

detector = FastPathDetector()
detector.load_keywords([
    ("cooking", ["recipe", "bake"], 1.0),
    ("programming", ["python", "rust"], 1.0),
])

result = detector.detect("How do I bake a cake?", previous_domain="programming")
print(result.level.value, result.detected_domain)   # complete_change cooking
```

## Documentation

- [Getting started](docs/GETTING-STARTED.md) — install, the first detection,
  choosing a strategy, plugging in a model, using it from Rust.
- [Reference](docs/REFERENCE.md) — every class, parameter, error and limit.
- [Changelog](CHANGELOG.md)
- [Security policy](SECURITY.md)
- [Releasing](docs/RELEASING.md)

## Development

```bash
python -m venv .venv && . .venv/bin/activate
pip install maturin pytest
maturin develop --release

cargo test --workspace
LISABA_DIGRESSION_REQUIRE_EXTENSION=1 pytest tests/
cargo clippy --workspace -- -D warnings
cargo fmt --all -- --check
```

`LISABA_DIGRESSION_REQUIRE_EXTENSION=1` makes the Python tests fail when the
extension does not import, instead of skipping.

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
