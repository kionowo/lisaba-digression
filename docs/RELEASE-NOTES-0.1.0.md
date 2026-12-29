# lisaba-digression 0.1.0

The first public release. The Python package is on PyPI, with wheels for
Linux, Windows and macOS (Python 3.12):

```bash
pip install lisaba-digression
```

The Rust core, `lisaba-digression-core`, is used from this repository:

```toml
[dependencies]
lisaba-digression-core = { git = "https://github.com/kionowo/lisaba-digression", tag = "v0.1.0" }
```

## What it does

Tells whether a new message stays on the conversation's topic: keyword
matching in microseconds, an optional LLM (a Python callable, or the
`LlmService` trait in Rust) with a timeout, retries and a rate limit on every
call, and detection of topic drift and follow-up questions. See
[Getting started](https://github.com/kionowo/lisaba-digression/blob/v0.1.0/docs/GETTING-STARTED.md) and the [reference](https://github.com/kionowo/lisaba-digression/blob/v0.1.0/docs/REFERENCE.md).

## Before this release

An internal milestone, also numbered 0.1.0, was never published. What changed
since, several items breaking for code written against it, is in the
[changelog](https://github.com/kionowo/lisaba-digression/blob/v0.1.0/CHANGELOG.md#010---2026-12-25).

## Minimum supported Rust version

1.88.
