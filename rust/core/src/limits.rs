//! How much input a detector will look at, in one place.
//!
//! The slow path has budgeted its prompt for a while: it is billed per token,
//! so somebody counted. The two local detectors were never budgeted, because
//! nothing bills them — and that is exactly why they were the ones a caller
//! could turn into a stall. The fast path builds a framed copy of the whole
//! message and runs an automaton over it; the drift detector tokenises the
//! current query and every history entry it compares. Both grow with the
//! input, and neither had an upper bound: one 40 MB message, or a history
//! grown over a long session, is CPU and allocation nobody asked for, on the
//! request path, holding a lock.
//!
//! A cut is not a loss here. A domain keyword decides the fast path's verdict
//! and it appears in the first sentences or not at all; drift is measured
//! against recent turns by construction. What a cut prevents is one caller
//! deciding how long everyone else waits.

use crate::error::{DigressionError, DigressionResult};

/// The largest prefix of `s` that fits in `max_bytes` AND is valid UTF-8.
///
/// **This is the panic.** `&message[..MAX]` slices by BYTE, and `str` indexing
/// panics when the index is not a character boundary. Any message whose cut
/// falls inside a multi-byte character — an accent, a CJK character, an emoji,
/// which is to say most non-English text — aborts the process.
pub fn truncate_on_char_boundary(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// What a detector will read of one request.
///
/// Shared by [`crate::FastPathDetector`] and [`crate::TopicDriftDetector`] so
/// there is one vocabulary and one default. The slow path keeps
/// [`crate::PromptLimits`] separately: it budgets a PROMPT — instructions,
/// heading, per-entry cut — which is a different thing measured for a
/// different reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InputLimits {
    /// The current message. Cut on a character boundary, never mid-character.
    pub max_message_bytes: usize,
    /// How many history entries are considered at all — the newest ones.
    pub max_history_messages: usize,
    /// Total bytes across the history entries considered, newest first. An
    /// entry that does not fit in what is left is not included, and nothing
    /// older than it is either.
    pub max_history_bytes: usize,
}

impl Default for InputLimits {
    fn default() -> Self {
        Self {
            // The same figure the prompt budget allows one message, so the two
            // detectors do not disagree about what "the message" is.
            max_message_bytes: 10_000,
            max_history_messages: 50,
            max_history_bytes: 20_000,
        }
    }
}

impl InputLimits {
    /// Reject limits under which no detection can say anything.
    ///
    /// A history of 0 entries is allowed — it means "compare nothing" and some
    /// callers want that. A message of 0 bytes is not: every message would be
    /// read as empty and every verdict would be the same one.
    pub fn validate(&self) -> DigressionResult<()> {
        if self.max_message_bytes == 0 {
            return Err(DigressionError::ConfigurationError(
                "max_message_bytes must be at least 1: with 0 every message is read as empty"
                    .to_string(),
            ));
        }
        if self.max_history_messages > 0 && self.max_history_bytes == 0 {
            return Err(DigressionError::ConfigurationError(
                "max_history_bytes must be at least 1 when max_history_messages is not 0; \
                 set max_history_messages to 0 to consider no history"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// The same limits with a different history count.
    pub fn with_history_messages(mut self, messages: usize) -> Self {
        self.max_history_messages = messages;
        self
    }

    /// The part of `message` a detector reads.
    pub fn message<'a>(&self, message: &'a str) -> &'a str {
        truncate_on_char_boundary(message, self.max_message_bytes)
    }

    /// The history a detector reads: the newest entries that fit both bounds,
    /// returned oldest-first so a caller can treat them as a conversation.
    ///
    /// Selection walks backwards from the newest. It stops at the first entry
    /// that does not fit the remaining byte budget rather than skipping it for
    /// a smaller older one — a history with a hole in the middle is not a
    /// conversation, and a similarity measured over one says nothing.
    pub fn history<'a>(&self, entries: &'a [String]) -> Vec<&'a str> {
        let mut kept: Vec<&'a str> = Vec::new();
        let mut budget = self.max_history_bytes;

        for entry in entries.iter().rev().take(self.max_history_messages) {
            if entry.len() > budget {
                break;
            }
            budget -= entry.len();
            kept.push(entry.as_str());
        }

        kept.reverse();
        kept
    }
}
