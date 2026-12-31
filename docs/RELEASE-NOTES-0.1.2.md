# lisaba-digression 0.1.2

Python 3.13 and 3.14 are supported, beside 3.12: one wheel per platform serves
them all.

```bash
pip install --upgrade lisaba-digression
```

The slow path decides better, in Rust and in Python; the interface is that of 0.1.1:

- without an LLM, it reads whole words. "distribution" holds "but", and was a change
  of topic;
- an LLM's answer in a Markdown code block is read, and no longer refused and paid
  for again;
- the rate limit gives back its permits at the configured rate, however often it is
  asked.

Minimum supported Rust version: 1.88.
