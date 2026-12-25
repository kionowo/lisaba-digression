"""The LLM provider, validation, the shared runtime and the GIL, from Python.

Run only when the compiled extension is installed (`maturin develop`).
"""

from __future__ import annotations

import json
import math
import os
import threading
import time

import pytest

# In CI and on a built wheel the extension MUST import: a skip there would
# pass a release that cannot be installed.
if os.environ.get("LISABA_DIGRESSION_REQUIRE_EXTENSION"):
    import lisaba_digression as ld
else:
    ld = pytest.importorskip("lisaba_digression")

CATEGORIES = [
    ("cooking", ["recipe", "bake"], 1.0),
    ("programming", ["python", "rust"], 1.0),
]
NON_FINITE = [math.nan, math.inf, -math.inf]


def answer(domain="general", level="minor_shift", confidence=0.9):
    return json.dumps(
        {
            "level": level,
            "confidence": confidence,
            "detected_domain": domain,
            "reasoning": "because",
        }
    )


class RecordingProvider:
    """Answers with a fixed JSON reply and remembers every prompt."""

    def __init__(self, response=None):
        self.prompts = []
        self.response = answer() if response is None else response

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.response


# ---------------------------------------------------------------------------
# The configured provider is what the slow path calls
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strategy", ["slow_only", "fast_then_slow", "hybrid"])
def test_every_strategy_with_a_slow_path_calls_the_provider(strategy):
    provider = RecordingProvider(answer(domain="weather"))
    det = ld.DigressionDetector(strategy=strategy, llm=provider)
    det.load_keywords(CATEGORIES)

    # No keyword matches, so fast_then_slow's fast confidence (0.5) is below
    # the 0.7 threshold and it falls through to the slow path.
    result = det.detect("is it going to rain tomorrow", previous_domain=None)

    assert len(provider.prompts) == 1
    assert "is it going to rain tomorrow" in provider.prompts[0]
    assert result.detected_domain == "weather"


def test_fast_only_never_calls_the_provider():
    provider = RecordingProvider()
    det = ld.DigressionDetector(strategy="fast_only", llm=provider)
    det.load_keywords(CATEGORIES)

    det.detect("is it going to rain tomorrow", previous_domain=None)

    assert provider.prompts == []


def test_the_history_reaches_the_provider():
    provider = RecordingProvider()
    det = ld.DigressionDetector(strategy="slow_only", llm=provider)

    det.detect_with_context("and the oven temperature?", ["how do I bake bread"], "cooking")

    assert "how do I bake bread" in provider.prompts[0]


# ---------------------------------------------------------------------------
# An absent domain stays absent
# ---------------------------------------------------------------------------


def test_an_llm_naming_no_domain_gives_none():
    det = ld.DigressionDetector(strategy="slow_only", llm=RecordingProvider(answer(domain=None)))

    assert det.detect("hello there", None).detected_domain is None


def test_no_keyword_match_gives_none():
    det = ld.DigressionDetector(strategy="fast_only")
    det.load_keywords(CATEGORIES)

    result = det.detect("the weather is nice", None)

    assert result.detected_domain is None
    assert result.previous_domain is None


def test_hybrid_falls_back_to_the_keyword_domain():
    det = ld.DigressionDetector(strategy="hybrid", llm=RecordingProvider(answer(domain=None)))
    det.load_keywords(CATEGORIES)

    assert det.detect("share a bread recipe", None).detected_domain == "cooking"


# ---------------------------------------------------------------------------
# Provider failures are exceptions that say what failed
# ---------------------------------------------------------------------------


def test_a_provider_exception_is_an_llm_provider_error():
    def broken(prompt):
        raise ConnectionError("provider unreachable")

    det = ld.DigressionDetector(strategy="slow_only", llm=broken, max_retries=1)

    with pytest.raises(ld.LlmProviderError) as excinfo:
        det.detect("hello", None)

    assert "ConnectionError" in str(excinfo.value)
    assert "provider unreachable" in str(excinfo.value)
    # Still a RuntimeError, so existing `except RuntimeError` handlers catch it.
    assert isinstance(excinfo.value, RuntimeError)


def test_a_reply_that_is_not_text_is_an_llm_provider_error():
    det = ld.DigressionDetector(strategy="slow_only", llm=lambda prompt: 42, max_retries=1)

    with pytest.raises(ld.LlmProviderError):
        det.detect("hello", None)


def test_a_reply_that_is_not_the_json_asked_for_is_an_llm_provider_error():
    det = ld.DigressionDetector(strategy="slow_only", llm=lambda prompt: "sure!", max_retries=1)

    with pytest.raises(ld.LlmProviderError):
        det.detect("hello", None)


def test_a_provider_that_hangs_raises_llm_timeout_error():
    release = threading.Event()

    def hanging(prompt):
        release.wait(10)
        return answer()

    det = ld.DigressionDetector(
        strategy="slow_only", llm=hanging, llm_timeout_seconds=0.2, max_retries=1
    )
    start = time.monotonic()
    try:
        with pytest.raises(ld.LlmTimeoutError):
            det.detect("hello", None)
    finally:
        release.set()

    assert time.monotonic() - start < 5
    assert issubclass(ld.LlmTimeoutError, ld.LlmProviderError)


def test_the_provider_must_be_callable():
    with pytest.raises(TypeError):
        ld.DigressionDetector(llm="not callable")


# ---------------------------------------------------------------------------
# Numeric settings: ValueError at the door
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("threshold", NON_FINITE + [-0.01, 1.01])
def test_a_confidence_threshold_outside_0_to_1_is_a_value_error(threshold):
    with pytest.raises(ValueError):
        ld.DigressionDetector(confidence_threshold=threshold)


@pytest.mark.parametrize("threshold", [0.0, 1.0])
def test_the_confidence_threshold_bounds_are_accepted(threshold):
    ld.DigressionDetector(confidence_threshold=threshold)


@pytest.mark.parametrize("weight", NON_FINITE + [-1.0])
@pytest.mark.parametrize("cls", ["FastPathDetector", "DigressionDetector"])
def test_a_bad_keyword_weight_is_a_value_error(cls, weight):
    det = getattr(ld, cls)()

    with pytest.raises(ValueError):
        det.load_keywords([("domain", ["keyword"], weight)])


@pytest.mark.parametrize("threshold", NON_FINITE + [-0.1, 1.5])
def test_a_drift_threshold_outside_0_to_1_is_a_value_error(threshold):
    with pytest.raises(ValueError):
        ld.TopicDriftDetector(similarity_threshold=threshold)


def test_drift_bounds_are_accepted_and_an_empty_window_is_not():
    ld.TopicDriftDetector(similarity_threshold=0.0)
    ld.TopicDriftDetector(similarity_threshold=1.0)

    with pytest.raises(ValueError):
        ld.TopicDriftDetector(max_history_window=0)


@pytest.mark.parametrize("seconds", [0.0, -1.0] + NON_FINITE)
def test_a_bad_llm_timeout_is_a_value_error(seconds):
    with pytest.raises(ValueError):
        ld.DigressionDetector(llm=RecordingProvider(), llm_timeout_seconds=seconds)


def test_zero_retries_is_a_value_error():
    with pytest.raises(ValueError):
        ld.DigressionDetector(llm=RecordingProvider(), max_retries=0)


# ---------------------------------------------------------------------------
# One runtime for the module, and no GIL while Rust works
# ---------------------------------------------------------------------------


def _thread_count():
    try:
        return len(os.listdir("/proc/self/task"))
    except FileNotFoundError:
        pytest.skip("counting threads needs /proc")


def test_many_detectors_do_not_add_threads():
    warm = ld.FastPathDetector()
    warm.load_keywords(CATEGORIES)
    warm.detect("bake")
    before = _thread_count()

    detectors = []
    for i in range(200):
        fast = ld.FastPathDetector()
        fast.load_keywords(CATEGORIES)
        det = ld.DigressionDetector(strategy="fast_only", fast_path=fast)
        det.detect(f"bake {i}")
        detectors.append(det)

    # Each detector used to start a runtime with a worker thread per CPU core.
    assert _thread_count() - before < 10


def test_other_python_threads_run_while_a_provider_call_is_in_flight():
    started = threading.Event()
    release = threading.Event()

    def provider(prompt):
        started.set()
        if not release.wait(10):
            raise TimeoutError("the test never released the provider")
        return answer()

    det = ld.DigressionDetector(strategy="slow_only", llm=provider)
    results = []
    worker = threading.Thread(target=lambda: results.append(det.detect("hello", None)))
    worker.start()

    # The provider can only start if detect() let go of the GIL, and this
    # thread can only see it start if the GIL is not held for the whole call.
    assert started.wait(10), "the provider never ran"
    release.set()
    worker.join(10)

    assert len(results) == 1
    assert results[0].detected_domain == "general"


def test_concurrent_provider_calls_overlap():
    def provider(prompt):
        time.sleep(0.5)
        return answer()

    det = ld.DigressionDetector(strategy="slow_only", llm=provider)
    results = []
    threads = [
        threading.Thread(target=lambda i=i: results.append(det.detect(f"message {i}", None)))
        for i in range(4)
    ]

    start = time.monotonic()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    elapsed = time.monotonic() - start

    assert len(results) == 4
    # One after another this takes 2 seconds.
    assert elapsed < 1.5, elapsed


def test_keyword_detection_lets_other_threads_run():
    fast = ld.FastPathDetector()
    fast.load_keywords(CATEGORIES)
    message = "bake a loaf of bread with a good recipe " * 400_000

    start = time.monotonic()
    fast.detect(message)
    if time.monotonic() - start < 0.2:
        pytest.skip("detection too fast on this machine to observe other threads")

    ticks = []
    done = threading.Event()

    def tick():
        while not done.is_set():
            ticks.append(time.monotonic())
            time.sleep(0.005)

    ticker = threading.Thread(target=tick)
    ticker.start()
    time.sleep(0.05)
    begin = time.monotonic()
    fast.detect(message + " once more")
    end = time.monotonic()
    done.set()
    ticker.join()

    during = [t for t in ticks if begin <= t <= end]
    # Holding the GIL, detect() would freeze the ticker for the whole call.
    assert len(during) >= 5, (len(during), end - begin)


# ---------------------------------------------------------------------------
# A reply with a level the prompt does not offer is rejected, not made up
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("level", ["sideways", "", "   ", "minor-shift", "minor shift", "continuaton"])
def test_an_undocumented_level_is_a_provider_error_and_is_retried(level):
    provider = RecordingProvider(answer(level=level))
    det = ld.DigressionDetector(strategy="slow_only", llm=provider, max_retries=2)

    with pytest.raises(ld.LlmProviderError) as excinfo:
        det.detect("hello", None)

    assert "level" in str(excinfo.value)
    assert len(provider.prompts) == 2


def test_a_retry_after_an_undocumented_level_succeeds():
    replies = [answer(level="sideways"), answer(level="major_shift")]
    calls = []

    def provider(prompt):
        calls.append(prompt)
        return replies[min(len(calls), len(replies)) - 1]

    det = ld.DigressionDetector(strategy="slow_only", llm=provider, max_retries=3)

    assert det.detect("hello", None).level.value == "major_shift"
    assert len(calls) == 2


def test_a_rejected_reply_is_not_cached():
    provider = RecordingProvider(answer(level="sideways"))
    det = ld.DigressionDetector(strategy="slow_only", llm=provider, max_retries=1)
    with pytest.raises(ld.LlmProviderError):
        det.detect("hello", None)

    provider.response = answer(level="continuation")

    assert det.detect("hello", None).level.value == "continuation"
    assert len(provider.prompts) == 2


# ---------------------------------------------------------------------------
# A Python callable cannot be interrupted: no retry beside it, no queue behind it
# ---------------------------------------------------------------------------


def _wait_for(condition, seconds=10):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


def test_a_timed_out_callable_is_not_called_again():
    calls = []
    release = threading.Event()

    def hanging(prompt):
        calls.append(prompt)
        release.wait(10)
        return answer()

    det = ld.DigressionDetector(
        strategy="slow_only", llm=hanging, llm_timeout_seconds=0.2, max_retries=3
    )
    start = time.monotonic()
    try:
        with pytest.raises(ld.LlmTimeoutError):
            det.detect("hello", None)
        elapsed = time.monotonic() - start
    finally:
        release.set()

    # Three attempts with backoff take over a second, and would have called
    # the provider three times while the first one ran on.
    assert len(calls) == 1
    assert elapsed < 0.6, elapsed


def test_a_callable_finishing_late_starts_no_more_work():
    calls = []
    finished = threading.Event()
    release = threading.Event()

    def slow(prompt):
        calls.append(prompt)
        release.wait(10)
        finished.set()
        return answer(domain="late")

    det = ld.DigressionDetector(
        strategy="slow_only", llm=slow, llm_timeout_seconds=0.2, max_retries=3
    )
    with pytest.raises(ld.LlmTimeoutError):
        det.detect("hello", None)

    release.set()
    assert finished.wait(5)
    time.sleep(0.3)
    assert len(calls) == 1

    # The late reply reached nobody and was not cached: asking again calls again.
    assert det.detect("hello", None).detected_domain == "late"
    assert len(calls) == 2


def test_a_call_beyond_capacity_is_refused_at_once_and_never_queued():
    capacity = ld.MAX_CONCURRENT_LLM_CALLS
    release = threading.Event()
    started = []
    lock = threading.Lock()

    def hanging(prompt):
        with lock:
            started.append(prompt)
        release.wait(30)
        return answer()

    def fill_one_slot():
        det = ld.DigressionDetector(
            strategy="slow_only", llm=hanging, llm_timeout_seconds=3.0, max_retries=1
        )
        try:
            det.detect("fill a slot", None)
        except ld.LlmTimeoutError:
            pass

    extra_calls = []

    def counting(prompt):
        extra_calls.append(prompt)
        return answer()

    # The default retry count: a refusal must not use it.
    extra = ld.DigressionDetector(strategy="slow_only", llm=counting)
    fillers = [threading.Thread(target=fill_one_slot) for _ in range(capacity)]
    try:
        for thread in fillers:
            thread.start()
        assert _wait_for(lambda: len(started) == capacity), len(started)

        refused_before = ld.llm_calls_refused_at_capacity()
        start = time.monotonic()
        with pytest.raises(ld.LlmProviderError) as excinfo:
            extra.detect("one too many", None)

        assert "capacity" in str(excinfo.value)
        # Exactly one admission attempt. Retried, it would be three, spread
        # over the backoff, each one a chance to start work later.
        assert ld.llm_calls_refused_at_capacity() - refused_before == 1
        assert time.monotonic() - start < 1.0
        assert extra_calls == []
    finally:
        release.set()
        for thread in fillers:
            thread.join(10)

    # The stuck callables have returned, so their slots are free again.
    assert _wait_for(lambda: _detects(extra, "room again"))
    assert len(extra_calls) == 1


def _detects(det, message):
    try:
        det.detect(message, None)
        return True
    except ld.LlmProviderError:
        return False


# ---------------------------------------------------------------------------
# A confidence outside 0 to 1 is rejected, not clamped
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("confidence", [-0.1, -3, 1.0001, 1.5, 42])
def test_a_confidence_outside_0_to_1_is_a_provider_error_and_is_retried(confidence):
    provider = RecordingProvider(answer(confidence=confidence))
    det = ld.DigressionDetector(strategy="slow_only", llm=provider, max_retries=2)

    with pytest.raises(ld.LlmProviderError) as excinfo:
        det.detect("hello", None)

    assert "confidence" in str(excinfo.value)
    assert len(provider.prompts) == 2


def test_a_retry_after_an_invalid_confidence_succeeds():
    replies = [answer(confidence=1.5), answer(confidence=0.4)]
    calls = []

    def provider(prompt):
        calls.append(prompt)
        return replies[min(len(calls), len(replies)) - 1]

    det = ld.DigressionDetector(strategy="slow_only", llm=provider, max_retries=3)

    assert det.detect("hello", None).confidence == pytest.approx(0.4)
    assert len(calls) == 2


def test_a_reply_with_an_invalid_confidence_is_not_cached():
    provider = RecordingProvider(answer(confidence=-0.5))
    det = ld.DigressionDetector(strategy="slow_only", llm=provider, max_retries=1)
    with pytest.raises(ld.LlmProviderError):
        det.detect("hello", None)

    provider.response = answer(confidence=0.5)

    assert det.detect("hello", None).confidence == pytest.approx(0.5)
    assert len(provider.prompts) == 2


@pytest.mark.parametrize("confidence", [0.0, 1.0])
def test_the_confidence_bounds_are_accepted(confidence):
    det = ld.DigressionDetector(
        strategy="slow_only", llm=RecordingProvider(answer(confidence=confidence))
    )

    assert det.detect("hello", None).confidence == confidence
