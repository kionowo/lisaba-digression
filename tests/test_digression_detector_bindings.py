"""Binding-level tests for the PyO3 ``DigressionDetector`` (Comment 4).

These tests exercise the strategies that go through the fast path
(``fast_only``, ``fast_then_slow``, ``hybrid``) and verify:

1. Calling ``detect`` without loading keywords raises a clear RuntimeError
   instead of silently returning ``continuation`` for every message.
2. After ``load_keywords(...)`` the detector returns a real verdict.
3. A preconfigured ``FastPathDetector`` can be passed via the ``fast_path``
   constructor argument and the detector reuses its loaded keywords.

Run only when the compiled extension is installed (`maturin develop`).
"""

from __future__ import annotations

import os

import pytest

# In CI and on a built wheel the extension MUST import: a skip there would
# pass a release that cannot be installed.
if os.environ.get("LISABA_DIGRESSION_REQUIRE_EXTENSION"):
    import lisaba_digression as lisaba_digression
else:
    lisaba_digression = pytest.importorskip("lisaba_digression")

DigressionDetector = lisaba_digression.DigressionDetector
FastPathDetector = lisaba_digression.FastPathDetector


_CATEGORIES = [
    ("cooking", ["recipe", "bake", "fry", "ingredient"], 1.0),
    ("programming", ["python", "rust", "variable", "function"], 1.0),
]


@pytest.mark.parametrize("strategy", ["fast_only", "fast_then_slow", "hybrid"])
def test_detect_without_keywords_raises_clear_error(strategy):
    det = DigressionDetector(strategy=strategy)
    with pytest.raises(RuntimeError) as excinfo:
        det.detect("anything", previous_domain="cooking")
    assert "fast-path" in str(excinfo.value).lower()


@pytest.mark.parametrize("strategy", ["fast_only", "fast_then_slow", "hybrid"])
def test_detect_works_after_load_keywords(strategy):
    det = DigressionDetector(strategy=strategy)
    det.load_keywords(_CATEGORIES)
    result = det.detect("How do I bake a cake?", previous_domain="programming")
    assert result is not None
    assert result.level.value in {
        "continuation",
        "minor_shift",
        "major_shift",
        "complete_change",
        "topic_drift",
    }


def test_detector_accepts_preconfigured_fast_path():
    fast = FastPathDetector()
    fast.load_keywords(_CATEGORIES)
    det = DigressionDetector(strategy="fast_only", fast_path=fast)
    result = det.detect("share me a recipe please", previous_domain="programming")
    assert result is not None


def test_slow_only_strategy_does_not_require_keywords():
    """``slow_only`` never hits the fast path, so it must not raise even
    when keywords are absent."""
    det = DigressionDetector(strategy="slow_only")
    # No load_keywords call — should still return some result via the
    # heuristic fallback (no LLM service is configured here).
    result = det.detect("hello world", previous_domain=None)
    assert result is not None


def test_detect_with_context_requires_keywords_for_fast_strategies():
    det = DigressionDetector(strategy="fast_then_slow")
    with pytest.raises(RuntimeError):
        det.detect_with_context("foo", ["prior 1", "prior 2"], previous_domain=None)


# ---------------------------------------------------------------------------
# Text that is not ASCII, and history that is not small
#
# The slow path cut the message with `&message[..MAX_MESSAGE_LEN]`, which
# indexes a `str` by BYTE. Rust panics when that index is not a character
# boundary, and through PyO3 a panic arrives as `pyo3_runtime.PanicException` —
# not an exception any caller catches, and not a result. Any message whose
# 10 000th byte fell inside an accent, a CJK character or an emoji aborted the
# detection, which is to say most non-English text of that length.
#
# The history had the mirror problem: fifty ENTRIES, no size per entry, so the
# prompt grew with whatever people had typed.
# ---------------------------------------------------------------------------

#: 2, 3 and 4 bytes in UTF-8. At least one of them straddles any byte cap.
MULTIBYTE = ["é", "漢", "🙂", "ß", "→"]


@pytest.mark.parametrize("ch", MULTIBYTE)
def test_a_long_multibyte_message_returns_a_result(ch):
    det = DigressionDetector(strategy="slow_only")

    # Comfortably past the 10 000-byte cut, at a length that cannot divide
    # evenly by any of these character widths.
    message = ch * 8_001

    result = det.detect(message, previous_domain=None)

    assert result is not None
    assert result.level


@pytest.mark.parametrize("ch", MULTIBYTE)
def test_lengths_stepping_across_the_cut_never_abort(ch):
    """Walk the message across the boundary one character at a time. Whatever
    the character width, some of these land mid-character."""
    det = DigressionDetector(strategy="slow_only")
    width = len(ch.encode())

    for extra in range(8):
        chars = (10_000 // width) + extra
        result = det.detect(ch * chars, previous_domain=None)
        assert result is not None, f"{ch!r} at {chars} characters returned nothing"


def test_a_mixed_script_message_survives():
    det = DigressionDetector(strategy="slow_only")

    message = ("Bonjour, 漢字 and 🙂 mixed together. " * 400)[:12_000]

    assert det.detect(message, previous_domain=None) is not None


def test_a_huge_conversation_history_is_accepted():
    """Fifty turns of 100 KB each: five megabytes of prompt under the old
    rule. It must be bounded, and it must still answer."""
    det = DigressionDetector(strategy="slow_only")
    history = [f"turn {i} " * 12_000 for i in range(50)]

    result = det.detect_with_context("and what about the weather", history, None)

    assert result is not None


def test_one_enormous_history_entry_is_accepted():
    det = DigressionDetector(strategy="slow_only")

    result = det.detect_with_context("hello", ["x" * 500_000], None)

    assert result is not None


def test_history_full_of_multibyte_text_does_not_abort():
    """The truncation applies to history entries too, so the boundary bug was
    reachable from there as well."""
    det = DigressionDetector(strategy="slow_only")
    history = ["漢" * 3_000 for _ in range(50)]

    result = det.detect_with_context("🙂" * 5_000, history, "technology")

    assert result is not None


def test_more_than_ten_uncached_heuristic_calls_are_served():
    """A token was consumed at the door of the slow path, before anything
    decided whether an LLM was involved. With no LLM service configured — the
    binding's default — the eleventh distinct message failed with
    "Rate limit exceeded" for a purely local computation."""
    det = DigressionDetector(strategy="slow_only")

    for i in range(60):
        result = det.detect(f"a distinct uncached message number {i}", None)
        assert result is not None, f"call {i} was refused"


def test_reloading_keywords_changes_the_next_verdict_immediately():
    """A verdict cached under the previous keyword map used to be served until
    its TTL ran out — an hour by default — so a corrected mapping looked like
    it had not been applied."""
    fast = FastPathDetector()
    fast.load_keywords([("technology", ["kayak"], 1.0)])
    det = DigressionDetector(strategy="fast_only", fast_path=fast)

    before = det.detect("I bought a kayak", previous_domain=None)
    assert before.detected_domain == "technology"

    fast.load_keywords([("sport", ["kayak"], 1.0)])
    after = det.detect("I bought a kayak", previous_domain=None)

    assert after.detected_domain == "sport"


# ── A follow-up question, asked when the previous domain is known ───────────
#
# The fast path scores a message against the previous domain. A message with
# no domain keyword at all — "what about that?" — and a known previous domain
# is scored a major shift. That is the plainest follow-up a user types, and
# every strategy announced it as a change of subject: the follow-up detector
# that exists to catch it only ran on a verdict that was already a
# continuation.
#
# These go through the binding, not the crate, because that is the surface a
# Python application calls and it is where the two getters below live.

_ONE_TURN = ["what temperature should I bake the bread at"]


@pytest.mark.parametrize("strategy", ["fast_only", "fast_then_slow", "hybrid"])
def test_a_followup_is_not_a_digression(strategy):
    det = DigressionDetector(strategy=strategy)
    det.load_keywords(_CATEGORIES)

    # "but" is what the slow path's heuristic reads as a major shift, so
    # fast_then_slow and hybrid reach the overlay with a shift verdict too and
    # the three strategies test the same thing.
    result = det.detect_with_context(
        "but what about that?", _ONE_TURN, previous_domain="cooking"
    )

    assert result.level.value == "continuation", (
        f"{strategy} called a follow-up {result.level.value}"
    )
    assert result.is_followup is True


def test_the_overridden_verdict_is_still_readable():
    """What the detector would have said without the history is not thrown
    away — a caller that wants to log it, or to weigh it, can."""
    det = DigressionDetector(strategy="fast_only")
    det.load_keywords(_CATEGORIES)

    result = det.detect_with_context(
        "what about that?", _ONE_TURN, previous_domain="cooking"
    )

    assert result.level.value == "continuation"
    assert result.followup_overrode_level == "major_shift"


def test_one_earlier_turn_is_enough():
    """The gate used to want two. A conversation's SECOND message has one
    turn behind it, which is where a follow-up is most likely."""
    det = DigressionDetector(strategy="fast_only")
    det.load_keywords(_CATEGORIES)

    result = det.detect_with_context(
        "can you explain that further?",
        ["how long do I fry the onions"],
        previous_domain="cooking",
    )

    assert result.is_followup is True
    assert result.level.value == "continuation"


@pytest.mark.parametrize("strategy", ["fast_only", "fast_then_slow", "hybrid"])
def test_a_real_change_of_subject_is_still_reported(strategy):
    """The override is not a blanket amnesty."""
    det = DigressionDetector(strategy=strategy)
    det.load_keywords(_CATEGORIES)

    result = det.detect_with_context(
        "how do I declare a variable in rust", _ONE_TURN, previous_domain="cooking"
    )

    assert result.is_followup is False
    assert result.followup_overrode_level is None
    assert result.level.value != "continuation", (
        f"{strategy} called a change of domain a continuation"
    )


# ── How much input a detector reads ────────────────────────────────────────
#
# The slow path budgets its prompt because it is billed per token. The two
# local detectors were never budgeted, because nothing bills them — which is
# why they were the ones a caller could turn into a stall. Keyword scanning
# frames a copy of the whole message; drift detection tokenises the query and
# every history entry it compares. One 40 MB message, or a history grown over
# a long session, is work nobody asked for on the request path.
#
# Three names, the same three everywhere: `max_message_bytes`,
# `max_history_messages`, `max_history_bytes`.

TopicDriftDetector = lisaba_digression.TopicDriftDetector


def test_the_limits_in_force_are_readable():
    assert FastPathDetector().limits == {
        "max_message_bytes": 10_000,
        "max_history_messages": 50,
        "max_history_bytes": 20_000,
    }


def test_a_message_is_cut_and_a_keyword_past_the_cut_is_not_seen():
    det = FastPathDetector(max_message_bytes=12)
    det.load_keywords([("cooking", ["sourdough"], 1.0)])

    assert det.detect("xxxxxxxxxxxxxx sourdough").detected_domain is None
    assert det.detect("sourdough").detected_domain == "cooking"


def test_the_cut_never_falls_inside_a_character():
    """A byte slice through a multi-byte character aborts the process. Most
    non-English text is multi-byte."""
    det = FastPathDetector(max_message_bytes=10)
    det.load_keywords([("cooking", ["pain"], 1.0)])

    # Four bytes each, so a 10-byte cut lands mid-character.
    det.detect("🍞🍞🍞🍞🍞")
    det.detect("où est le pain au levain ?")


def test_limits_that_read_nothing_are_refused():
    with pytest.raises(ValueError) as excinfo:
        FastPathDetector(max_message_bytes=0)
    assert "max_message_bytes" in str(excinfo.value)


def test_a_history_entry_past_the_budget_is_not_compared():
    det = TopicDriftDetector(max_history_window=3, max_history_bytes=40)

    query = "the passport office opening hours downtown"
    small = "how long do I bake the bread"
    # The same words as the query, so comparing it WOULD move the average.
    huge = "passport office opening hours downtown " * 50_000

    with_huge = det.detect_drift(query, [huge, small])
    alone = det.detect_drift(query, [small])

    assert with_huge.avg_similarity == alone.avg_similarity
    assert with_huge.is_drift == alone.is_drift
    assert alone.is_drift


def test_one_setting_bounds_both_detectors():
    """A limit given to the detector reaches the drift overlay: the drift
    window stays 5, the byte budgets are the ones asked for."""
    det = DigressionDetector(
        strategy="fast_only", max_message_bytes=64, max_history_bytes=128
    )
    det.load_keywords(_CATEGORIES)

    result = det.detect_with_context(
        "what about that?", ["how long do I fry the onions"], previous_domain="cooking"
    )
    assert result.is_followup is True


def test_limits_and_a_ready_made_fast_path_are_not_both_accepted():
    """Silently ignoring one of two contradictory settings is the failure to
    avoid: the caller would read a number that does nothing."""
    fast = FastPathDetector(max_message_bytes=32)
    with pytest.raises(ValueError) as excinfo:
        DigressionDetector(strategy="fast_only", fast_path=fast, max_message_bytes=64)
    assert "fast_path" in str(excinfo.value)
