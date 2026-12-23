//! The flat training and held-out streams.

use crate::Corpus;

/// One part in this many of each source is held out.
const HELD_OUT_DIVISOR: usize = 20;
/// Fewer tokens than this on either side are not worth a split.
const MIN_SPLIT_TOKENS: usize = 32;

impl Corpus {
    pub(crate) fn rebuild_flat_if_needed(&mut self) {
        if !self.dirty {
            return;
        }
        self.flat_cache.clear();
        self.spans.clear();
        self.val_cache.clear();
        self.val_spans.clear();
        for id in &self.order {
            let tokens = self.sources.get(id).map_or(&[][..], Vec::as_slice);
            let held = tokens.len() / HELD_OUT_DIVISOR;
            let split = tokens.len() - held;
            // A source too small to split stays in training. Its held-out span
            // is empty, so the lists stay aligned with `order`.
            let split = if held < MIN_SPLIT_TOKENS || split < MIN_SPLIT_TOKENS {
                tokens.len()
            } else {
                split
            };
            let (train, held_out) = tokens.split_at(split);
            self.spans.push((self.flat_cache.len(), train.len()));
            self.flat_cache.extend_from_slice(train);
            self.val_spans.push((self.val_cache.len(), held_out.len()));
            self.val_cache.extend_from_slice(held_out);
        }
        self.dirty = false;
    }

    /// Tokens training draws from.
    pub fn training_tokens(&mut self) -> usize {
        self.rebuild_flat_if_needed();
        self.flat_cache.len()
    }

    /// Tokens held out of training.
    pub fn validation_tokens(&mut self) -> usize {
        self.rebuild_flat_if_needed();
        self.val_cache.len()
    }

    /// Whether there is enough text for one training window.
    pub fn can_sample(&mut self, context_len: usize) -> bool {
        self.training_tokens() > context_len
    }

    /// Whether there is enough held-out text to measure anything.
    pub fn can_validate(&mut self, context_len: usize) -> bool {
        self.validation_tokens() > context_len.saturating_add(1)
    }
}
