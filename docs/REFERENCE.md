# Reference

Python names first; the Rust core is at the end. Every default below is the
value in the code, and every example output was produced by running it.

## Levels

| `level.value` | `level.score` | Meaning |
|---|---|---|
| `continuation` | 0.0 | Same topic |
| `minor_shift` | 0.33 | A small move, still related |
| `major_shift` | 0.67 | A move to a loosely related topic |
| `complete_change` | 1.0 | An unrelated topic |
| `topic_drift` | 0.5 | The conversation has drifted over its last messages |

`topic_drift` comes only from `detect_with_context()`.

## `DigressionResult`

| Attribute | Type | Meaning |
|---|---|---|
| `level` | `DigressionLevel` | The verdict; `.value` is the name, `.score` the number above |
| `confidence` | `float` | 0 to 1 |
| `detected_domain` | `str` or `None` | The domain of the message; `None` when no keyword matched and the model named none |
| `previous_domain` | `str` or `None` | The `previous_domain` you passed |
| `method_used` | `str` | `fast_path`, `slow_path` or `hybrid` — for `fast_then_slow`, whichever answered |
| `is_followup` | `bool` | The message is a follow-up question (only from `detect_with_context()`) |
| `followup_overrode_level` | `str` or `None` | The level the strategy gave before a follow-up turned it into `continuation` (`minor_shift`, `major_shift`, `complete_change`); `None` otherwise |
| `avg_similarity` | `float` or `None` | Keyword overlap with recent messages, set when drift was found |

## `FastPathDetector`

```python
FastPathDetector(
    cache_size=1000,
    cache_ttl_seconds=3600,
    max_message_bytes=None,      # see Input limits; None means the default
    max_history_messages=None,
    max_history_bytes=None,
)
```

`limits` is the input limits in force, as a dict.

### `load_keywords(categories)`

`categories` is a list of `(name, keywords, weight)`. It replaces the previous
keywords and empties the result cache.

Raises `ValueError`, keeping the previous keywords, when:

- a weight is not a finite number of 0 or more;
- a domain name appears twice;
- a keyword has no letter or digit, so could never match.

### How keywords match

- The message and the keywords are cut into words of letters and digits,
  lowercased and stemmed in English. `bake` matches "Baking?"; `recipe`
  matches "RECIPES".
- A keyword matches whole words: `car` does not match "cart".
- A keyword of several words matches them in order: `machine learning` does
  not match "learning machine".
- Overlapping keywords: the longest one starting first wins. "machine
  learning" counts for `machine learning`, not also for `learning`.
- A keyword listed by several domains adds its domain's weight to each.
- Scores are divided by the best one, so the best domain scores 1.0. A tie
  goes to the domain loaded first.

### `detect(message, previous_domain=None)`

Raises `ValueError` if no keywords were loaded. The verdict:

| `previous_domain` | Keyword match | Level | Confidence |
|---|---|---|---|
| none | none | `continuation` | 0.5 |
| none | a domain | `minor_shift` | 0.6 |
| given | the same domain | `continuation` | that domain's score |
| given | another domain | by score gap: < 0.3 `minor_shift`, < 0.6 `major_shift`, else `complete_change` | the detected score, at least 0.5 |
| given | none | `major_shift` | 0.4 |

The score gap is the detected domain's score minus the previous domain's score
in the same message; a previous domain with no keyword in the message scores 0.

## `DigressionDetector`

```python
DigressionDetector(
    strategy="fast_only",        # fast_only | slow_only | fast_then_slow | hybrid
    confidence_threshold=0.7,    # fast_then_slow: below this, ask the slow path
    cache_size=1000,             # per cache: keywords, and slow path
    cache_ttl_seconds=3600,
    fast_path=None,              # a FastPathDetector with its keywords loaded
    llm=None,                    # callable(prompt: str) -> str
    llm_timeout_seconds=None,    # per attempt; None means 30
    max_retries=3,               # attempts in total
    max_message_bytes=None,      # input limits, as FastPathDetector; not with fast_path=
    max_history_messages=None,
    max_history_bytes=None,
)
```

A `fast_path` brings its own input limits, and the drift check reads under the
same ones; passing input limits as well raises `ValueError`.

| Method | Does |
|---|---|
| `load_keywords(categories)` | As `FastPathDetector.load_keywords` |
| `detect(message, previous_domain=None)` | One message |
| `detect_with_context(message, context, previous_domain=None)` | One message; `context` is the earlier messages, oldest first |

Raises `RuntimeError` from `detect()` and `detect_with_context()` when the
strategy uses keywords and none were loaded. `slow_only` needs none.

### Strategies

| Strategy | Result |
|---|---|
| `fast_only` | The keyword verdict |
| `slow_only` | The slow-path verdict |
| `fast_then_slow` | The keyword verdict if its confidence ≥ `confidence_threshold`, else the slow-path verdict |
| `hybrid` | Level from 0.4 × keyword score + 0.6 × slow-path score (< 0.25 `continuation`, < 0.5 `minor_shift`, < 0.75 `major_shift`, else `complete_change`); confidence weighted the same way; the slow path's domain, or the keyword domain when it names none |

### `detect_with_context()`: follow-ups and drift

After the strategy's verdict, when `context` has at least one message:

1. a follow-up question sets `is_followup`. If the verdict was not
   `continuation`, it becomes `continuation` with confidence 0.8, and
   `followup_overrode_level` keeps the verdict it replaced;
2. otherwise, when the verdict is `continuation` and `context` has at least
   two messages: if the message shares too few keywords with the last five
   (a `TopicDriftDetector` with its defaults, under the detector's input
   limits), the level becomes `topic_drift` with confidence 0.8 and
   `avg_similarity` set.

### The slow path without a model

Without `llm`, the slow path is a rough heuristic, not a language model:

- "but", "however" or "by the way" in the message gives `major_shift`;
  "anyway", "speaking of" or "talking about" gives `minor_shift`. These are
  matched inside words, so "butter" counts as "but";
- otherwise `minor_shift` with no previous domain, `continuation` with one;
- the domain is `technology`, `business`, `science` or `general`, from a few
  fixed words;
- confidence starts at 0.5 and rises with message length, history and a
  previous domain, up to 1.0.

### LLM provider

`llm` is called with the prompt and must return the model's reply as `str`.
Not called by `fast_only`. See the table in [strategies](#strategies) for the
others.

**The reply.** JSON with:

| Field | Required | Accepted values |
|---|---|---|
| `level` | yes | `continuation`, `minor_shift`, `major_shift`, `complete_change` (case and surrounding spaces ignored) |
| `confidence` | yes | a number from 0 to 1 |
| `detected_domain` | no | a string; null, missing or blank gives `None`; kept up to 256 bytes |
| `reasoning` | yes | a string; kept up to 2 000 bytes, in the result's metadata |

Anything else is a rejected reply.

**Attempts.**

| Outcome of an attempt | Retried | Raised after the last attempt |
|---|---|---|
| The function raised, or returned something that is not `str` | yes | `LlmProviderError` |
| Rejected reply | yes | `LlmProviderError` |
| Rate limit reached | yes | `LlmProviderError` ("Rate limit exceeded") |
| No reply within `llm_timeout_seconds` | **no** | `LlmTimeoutError` |
| Refused: 64 calls already running | **no** | `LlmProviderError` |

- Retries wait 200 ms, then 400 ms, doubling, up to `max_retries` attempts.
- **Rate limit**: 10 calls in a burst, 2 more per second, per detector. A call
  refused at capacity gives its permit back.
- **No retry after a timeout**: your function cannot be stopped and is still
  running.
- **At most `MAX_CONCURRENT_LLM_CALLS` (64) functions run at once** in the
  process, stuck ones included. `llm_calls_refused_at_capacity()` returns how
  many calls were refused since import.
- A function whose caller timed out before it started is never started.
- A failed detection is never cached, and there is no fallback to the
  heuristic once `llm` is set.
- The function runs on a worker thread while `detect()` releases the GIL. It
  must be thread-safe, must not call the detector, and cannot be `async`.

**The prompt** holds the instructions, the previous domain, the message (up to
10 000 bytes) and as much history as fits — newest first, each message up to
2 000 bytes, at most 50 messages — within 24 000 bytes in total. These limits
are not settable from Python.

## `TopicDriftDetector`

```python
TopicDriftDetector(
    similarity_threshold=0.3,   # below this average overlap: drift
    max_history_window=5,       # how many recent messages to compare with
    min_keyword_count=2,        # fewer keywords than this: no comparison
    min_query_words=3,          # shorter earlier messages are skipped
    max_message_bytes=None,     # input limits; the history count is max_history_window
    max_history_bytes=None,
)
```

`limits` is the input limits in force, as a dict.

| Method | Returns |
|---|---|
| `detect_drift(current_query, previous_queries)` | `TopicDriftResult`: `is_drift`, `avg_similarity`, `is_followup` |
| `extract_keywords(text)` | The words compared: lowercased, letters and digits only, 3 characters or more, common English words removed |

The overlap is the Jaccard similarity of the two keyword sets. A follow-up
question is never drift.

## Input limits

How much of a request the keyword and drift detectors read, so that one huge
message or a long session cannot stall the others. They are separate from the
prompt limits of the LLM provider.

| Setting | Default | What it bounds |
|---|---|---|
| `max_message_bytes` | 10 000 | The message; longer ones are cut on a character boundary |
| `max_history_messages` | 50 (5 for `TopicDriftDetector`) | The history entries considered, newest first |
| `max_history_bytes` | 20 000 | Their total size; the first entry, newest first, that does not fit ends the history |

Each must be at least 1, or the constructor raises `ValueError`.

## Errors

| Python | Raised when |
|---|---|
| `ValueError` | A setting cannot work: a threshold outside 0 to 1 (NaN and infinity included), a bad weight, `max_history_window=0`, an input limit of 0, input limits together with `fast_path`, `llm_timeout_seconds` not above 0, `max_retries=0` |
| `TypeError` | `llm` is not callable |
| `RuntimeError` | A keyword strategy is used before `load_keywords()` |
| `DigressionError` | Base of the two below; itself a `RuntimeError` |
| `LlmProviderError` | The model call failed, see [LLM provider](#llm-provider) |
| `LlmTimeoutError` | The last attempt got no reply in time; a `LlmProviderError` |

## Performance and threads

- All detectors in a process share one runtime with 2 worker threads, started
  on first use. Creating a detector creates no thread.
- Every detection releases the GIL while Rust works.
- Results are cached for `cache_ttl_seconds`: keyword verdicts by message and
  previous domain, slow-path verdicts by the prompt they were built from.
  Cache keys are SHA-256 digests, so a large message is not kept in memory.

## Rust core

Crate `lisaba-digression-core`.

| Item | Note |
|---|---|
| `FastPathDetector::new(cache_size, ttl_seconds)` | Default input limits |
| `FastPathDetector::with_limits(cache_size, ttl_seconds, InputLimits)` | Returns `Result` |
| `InputLimits { max_message_bytes, max_history_messages, max_history_bytes }` | `InputLimits::default()`: 10 000, 50, 20 000 |
| `truncate_on_char_boundary(s, max_bytes)` | The longest prefix within `max_bytes` that is valid UTF-8 |
| `SlowPathDetector::new(cache_size, ttl_seconds, max_retries)` | Heuristic only |
| `SlowPathDetector::with_llm_service(service, cache_size, ttl_seconds, max_retries)` | Default limits and timeout |
| `SlowPathDetector::with_settings(service, cache_size, ttl_seconds, max_retries, RateLimitConfig, PromptLimits, timeout)` | Returns `Result` |
| `DigressionDetector::new(fast, slow, strategy, threshold)` | Returns `Result` |
| `DigressionDetector::with_llm_service(fast, service, strategy, threshold)` | Returns `Result`; cache 1 000, TTL 3 600 s, 3 attempts |
| `DigressionDetector::with_llm_settings(..., RateLimitConfig, PromptLimits, timeout)` | Returns `Result` |
| `DomainCategory::new(name, keywords, weight)` | Returns `Result` |
| `TopicDriftDetector::new()` / `with_config(...)` / `with_limits(...)` | `with_config` and `with_limits` return `Result` |
| `DigressionDetector::with_topic_drift(TopicDriftDetector)` | Replaces the drift check's detector |
| `DEFAULT_LLM_TIMEOUT` | 30 s |
| `RateLimitConfig { permits: 10, refill_per_second: 2.0 }` | Defaults; `permits` ≥ 1, refill finite and ≥ 0 |
| `PromptLimits::default()` | 24 000-byte prompt, 10 000-byte message, 2 000 bytes per history message, 50 history messages |

**`LlmService`**: `async fn generate(&self, prompt) -> Result<String, DigressionError>`
and `fn cancellation(&self) -> CallCancellation`, which defaults to
`NotCancellable`. Override it with `Safe` only when dropping the future stops
the request; only then is a timed-out attempt retried. Return `LLMAtCapacity`
only for a call refused before any work began.

**`DigressionError`**, and what Python raises for each:

| Variant | Meaning | Python |
|---|---|---|
| `ConfigurationError` | A setting that cannot work | `ValueError` |
| `LLMServiceError` | The call failed | `LlmProviderError` |
| `LLMInvalidResponse` | The reply is not what the prompt asks for | `LlmProviderError` |
| `LLMAtCapacity` | Refused before starting; not retried | `LlmProviderError` |
| `LLMTimeout` | No reply within the timeout | `LlmTimeoutError` |
| `DetectionFailed` | Anything else | `DigressionError` |
