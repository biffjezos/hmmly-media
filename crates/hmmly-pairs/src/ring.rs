//! The pairs collected so far, and which of them are held out.

use std::collections::VecDeque;

use crate::{PATCH, Pair, PairError, pixels};

/// A block of this many consecutive pairs is one unit of the split.
pub const BLOCK: u64 = 20;
/// One block in this many is held out.
pub const SPLIT: u64 = 5;
/// Pairs this close (in sequence) to a held-out pair are not trained on.
pub const GAP: u64 = 3;
/// Pairs needed before training starts.
pub const MIN_TRAIN: usize = 16;

/// Bytes a pair takes in the ring, per pixel.
const PIXEL_BYTES: usize = 9;

/// Whether the pair with this number is held out.
#[must_use]
pub fn is_test(seq: u64) -> bool {
    (seq / BLOCK) % SPLIT == SPLIT - 1
}

/// Whether the pair is held out or next to one that is, and so not trained on.
#[must_use]
pub fn near_test(seq: u64) -> bool {
    (seq.saturating_sub(GAP)..=seq.saturating_add(GAP)).any(is_test)
}

/// One kept pair and its number.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sample {
    /// Its place in the order of arrival, from 0.
    pub seq: u64,
    /// The pair.
    pub pair: Pair,
}

/// The pairs collected so far, a ring: the oldest go when the budget is spent.
#[derive(Debug, Clone, Default)]
pub struct Pairs {
    samples: VecDeque<Sample>,
    bytes: usize,
    seq: u64,
    budget: usize,
}

impl Pairs {
    /// A ring that keeps about `budget_bytes` of pixels.
    #[must_use]
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget: budget_bytes,
            ..Self::default()
        }
    }

    /// Keep a pair.
    ///
    /// # Errors
    ///
    /// [`PairError::Pair`] when it is smaller than a crop or its planes do not
    /// have the sizes it says; it is then not counted.
    pub fn add(&mut self, pair: Pair) -> Result<(), PairError> {
        let size = pixels(&pair)
            .filter(|_| pair.w >= PATCH && pair.h >= PATCH)
            .and_then(|n| n.checked_mul(PIXEL_BYTES))
            .ok_or(PairError::Pair)?;
        self.bytes = self.bytes.saturating_add(size);
        self.samples.push_back(Sample {
            seq: self.seq,
            pair,
        });
        self.seq = self.seq.saturating_add(1);
        while self.bytes > self.budget {
            let Some(old) = self.samples.pop_front() else {
                break;
            };
            self.bytes = self
                .bytes
                .saturating_sub(old.pair.w * old.pair.h * PIXEL_BYTES);
        }
        Ok(())
    }

    /// The kept pairs, oldest first.
    #[must_use]
    pub fn samples(&self) -> &VecDeque<Sample> {
        &self.samples
    }

    /// Bytes of pixels kept.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// The number the next pair gets.
    #[must_use]
    pub fn seq(&self) -> u64 {
        self.seq
    }

    /// Drop every pair; the numbering goes on.
    pub fn clear(&mut self) {
        self.samples.clear();
        self.bytes = 0;
    }

    /// `(all, held out, trainable)`.
    #[must_use]
    pub fn counts(&self) -> (usize, usize, usize) {
        let test = self.samples.iter().filter(|s| is_test(s.seq)).count();
        let train = self.samples.iter().filter(|s| !near_test(s.seq)).count();
        (self.samples.len(), test, train)
    }
}
