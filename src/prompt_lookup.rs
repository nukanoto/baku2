//! Zero-cost prompt lookup N-gram speculative decoding (Hy4.1 Phase 9 Track 1).
//!
//! `PromptLookupDrafter` proposes draft tokens by matching the trailing
//! context (`history` + `seed_token`) against earlier occurrences in the
//! prompt / generated history and copying the continuation that followed.
//! This is 100% exact under the target model's own verification: every draft
//! is still accepted/rejected by the target verifier, so throughput improves
//! with zero quality loss. It costs no GPU work (pure CPU scan) and is
//! especially effective for code editing, RAG-style repeated spans, and
//! long repeated tool outputs.
//!
//! The drafter is intentionally stateless apart from a tiny cooldown counter:
//! callers gate on [`PromptLookupDrafter::is_ready`] before calling
//! [`PromptLookupDrafter::propose`], and report verification results via
//! [`PromptLookupDrafter::record_outcome`] so unproductive speculation is
//! throttled.

/// N-gram prompt lookup speculator.
#[derive(Debug, Clone)]
pub struct PromptLookupDrafter {
    min_ngram: usize,
    max_ngram: usize,
    min_continuation: usize,
    scan_window: usize,
    cooldown_steps: u32,
}

impl PromptLookupDrafter {
    /// Construct a drafter with explicit n-gram bounds.
    ///
    /// `min_ngram` is clamped to at least 2 (a match always needs at least one
    /// history token plus `seed_token`); `max_ngram` is clamped to at least
    /// `min_ngram`.
    pub fn new(min_ngram: usize, max_ngram: usize, min_continuation: usize) -> Self {
        let min_ngram = min_ngram.max(2);
        let max_ngram = max_ngram.max(min_ngram);
        Self {
            min_ngram,
            max_ngram,
            min_continuation,
            scan_window: 8192,
            cooldown_steps: 0,
        }
    }

    /// Hy4.1 defaults: n-gram 4..=8, at least 2 continuation tokens, scanning
    /// the most recent 8192 history tokens.
    pub fn default_hy41() -> Self {
        Self::new(4, 8, 2)
    }

    /// Reset transient state (cooldown). Call between requests.
    pub fn reset(&mut self) {
        self.cooldown_steps = 0;
    }

    /// True when the caller should attempt prompt-lookup speculation.
    pub fn is_ready(&self) -> bool {
        self.cooldown_steps == 0
    }

    /// Advance the cooldown timer by one step (saturating).
    pub fn tick_cooldown(&mut self) {
        self.cooldown_steps = self.cooldown_steps.saturating_sub(1);
    }

    /// Record how many draft tokens the target verifier accepted.
    /// Fewer than 2 accepted drafts arms a short 2-step cooldown.
    pub fn record_outcome(&mut self, accepted: usize) {
        self.cooldown_steps = if accepted < 2 { 2 } else { 0 };
    }

    /// Search `history` (tokens before `pos0`) for the longest suffix match
    /// `[history[len-(n-1)..len], seed_token]` with `n` in
    /// `min_ngram..=max_ngram` (longest `n` first, most-recent position first
    /// within the last `scan_window` tokens).
    ///
    /// Returns `Some((drafts, matched_n))` where `drafts.len()` is in
    /// `min_continuation..=max_drafts`, or `None` if there is no match or
    /// `max_drafts < min_continuation`.
    ///
    /// Pure with respect to `cooldown_steps`: callers gate on
    /// [`Self::is_ready`] themselves.
    pub fn propose(
        &self,
        history: &[u32],
        seed_token: u32,
        max_drafts: usize,
    ) -> Option<(Vec<u32>, usize)> {
        if max_drafts < self.min_continuation || self.min_continuation == 0 {
            return None;
        }
        let len = history.len();
        if len == 0 {
            return None;
        }
        let max_n = self.max_ngram.min(len + 1);
        if max_n < self.min_ngram {
            return None;
        }
        let min_start = len.saturating_sub(self.scan_window);
        for n in (self.min_ngram..=max_n).rev() {
            // Need n - 1 trailing history tokens to form the needle with seed.
            let tail_len = n - 1;
            let tail = &history[len - tail_len..];
            // The match occupies history[start..start + n], and must have at
            // least min_continuation tokens after it in history.
            let Some(max_start) = len.checked_sub(n + self.min_continuation) else {
                continue;
            };
            if min_start > max_start {
                continue;
            }
            for start in (min_start..=max_start).rev() {
                if history[start + n - 1] == seed_token
                    && history[start..start + n - 1] == *tail
                {
                    let cont_start = start + n;
                    let cont_end = (cont_start + max_drafts).min(len);
                    if cont_end <= cont_start {
                        continue;
                    }
                    return Some((history[cont_start..cont_end].to_vec(), n));
                }
            }
        }
        None
    }
}

impl Default for PromptLookupDrafter {
    fn default() -> Self {
        Self::default_hy41()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_longest_ngram_over_more_recent_short_match() {
        let d = PromptLookupDrafter::new(2, 4, 2);
        // Needle for n=4 is [7,8,9,100]; for n=3 it is [8,9,100].
        // n=4 match at start=0 -> continuation [50,51].
        // n=3 match at start=6 (more recent) -> continuation [60,61,62].
        let history = vec![
            7, 8, 9, 100, 50, 51, // n=4 match at 0
            8, 9, 100, 60, 61, 62, // n=3 match at 6
            7, 8, 9, // trailing tail for n=4
        ];
        let (drafts, n) = d.propose(&history, 100, 2).unwrap();
        assert_eq!(n, 4);
        assert_eq!(drafts, vec![50, 51]);
    }

    #[test]
    fn equal_length_picks_most_recent() {
        let d = PromptLookupDrafter::new(2, 2, 2);
        // n=2 needle = [last history token, seed] = [5, 5].
        // Matches at start=0 ([100,101]) and start=4 ([200,201]); start=4 is
        // more recent and must win.
        let history = vec![
            5, 5, 100, 101, // match at 0 -> cont [100,101]
            7, // separator
            5, 5, 200, 201, // match at 4 -> cont [200,201]
            5, // trailing tail token = 5
        ];
        let (drafts, n) = d.propose(&history, 5, 2).unwrap();
        assert_eq!(n, 2);
        assert_eq!(drafts, vec![200, 201]);
    }

    #[test]
    fn respects_min_continuation_and_max_drafts() {
        let d = PromptLookupDrafter::new(2, 2, 2);
        let history = vec![5, 5, 99, 5];
        // max_drafts < min_continuation -> None.
        assert_eq!(d.propose(&history, 5, 1), None);
        // Match at start=0, continuation [99, 5].
        let (drafts, n) = d.propose(&history, 5, 4).unwrap();
        assert_eq!(n, 2);
        assert_eq!(drafts, vec![99, 5]);
        // No room for min_continuation tokens after the match.
        assert_eq!(d.propose(&[5, 5], 5, 4), None);
    }

    #[test]
    fn max_drafts_caps_continuation_length() {
        let d = PromptLookupDrafter::new(2, 2, 2);
        let history = vec![5, 5, 10, 11, 12, 13, 14, 5];
        let (drafts, n) = d.propose(&history, 5, 3).unwrap();
        assert_eq!(n, 2);
        assert_eq!(drafts, vec![10, 11, 12]);
    }

    #[test]
    fn scan_window_limits_search() {
        let mut d = PromptLookupDrafter::new(2, 2, 2);
        d.scan_window = 4;
        // Match exists at start=0 but lies outside the 4-token scan window.
        let history = vec![5, 5, 10, 11, 12, 13, 14, 5];
        assert_eq!(d.propose(&history, 5, 4), None);
        // Widen the window so the match is visible again.
        d.scan_window = 8192;
        assert_eq!(
            d.propose(&history, 5, 4),
            Some((vec![10, 11, 12, 13], 2))
        );
    }

    #[test]
    fn handles_empty_short_and_no_match() {
        let d = PromptLookupDrafter::default_hy41();
        assert_eq!(d.propose(&[], 1, 4), None);
        assert_eq!(d.propose(&[1, 2], 3, 4), None);
        let history: Vec<u32> = (0..64).collect();
        assert_eq!(d.propose(&history, 999, 4), None);
        let hist = vec![1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 9];
        assert_eq!(d.propose(&hist, 4, 1), None);
    }

    #[test]
    fn cooldown_lifecycle() {
        let mut d = PromptLookupDrafter::default_hy41();
        assert!(d.is_ready());
        d.record_outcome(0);
        assert!(!d.is_ready());
        d.tick_cooldown();
        assert!(!d.is_ready());
        d.tick_cooldown();
        assert!(d.is_ready());
        d.tick_cooldown(); // saturates at 0
        assert!(d.is_ready());

        d.record_outcome(1);
        assert!(!d.is_ready());
        d.record_outcome(2);
        assert!(d.is_ready());
        d.record_outcome(5);
        assert!(d.is_ready());

        d.record_outcome(0);
        d.reset();
        assert!(d.is_ready());
    }

    #[test]
    fn realistic_repeated_rust_snippet() {
        let snippet = [101u32, 202, 303, 404, 505, 606, 707, 808];
        let mut history = vec![1u32, 2, 3, 4];
        // First occurrence in the prompt followed by continuation tokens.
        history.extend_from_slice(&snippet);
        history.extend_from_slice(&[900, 901, 902, 903]);
        // Unrelated context between the two occurrences.
        history.extend(1000..1200);
        // Second occurrence, truncated so the trailing 7 tokens are
        // snippet[0..7]; the caller passes snippet[7] as seed_token.
        history.extend_from_slice(&snippet[..7]);
        let d = PromptLookupDrafter::default_hy41();
        let (drafts, n) = d.propose(&history, snippet[7], 4).unwrap();
        assert_eq!(n, 8);
        assert_eq!(drafts, vec![900, 901, 902, 903]);
    }
}
