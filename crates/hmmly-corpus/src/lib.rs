//! A training corpus held in memory.
//!
//! The caller owns the source texts and hands each one over with
//! [`Corpus::upsert`]; the corpus keeps the cleaned text and token stream,
//! holds part of every source out, and draws batches. Randomness comes from the
//! caller as a [`hmmly_random::RandomSource`].

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use hmmly_text::{PreparedStats, prepare};
use hmmly_tokenizer::{
    Encoding, Tokenizer, TokenizerError, TrainOptions, TrainProgress, wrap_with_boundaries,
};

mod cache;
mod dedup;
mod sampling;
mod stats;
mod store;
#[cfg(test)]
mod test_random;

pub use cache::VocabularyCache;
pub use sampling::{Batch, BatchDraw, ProgressError};
pub use stats::{SourceStats, words};

use sampling::WindowCursor;

/// Default share of training windows that start at a source's beginning.
const DEFAULT_BOUNDARY_SAMPLE_RATE: f32 = 0.4;

/// How training windows are shared out among sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SourceBalance {
    /// Every source gets the same number of windows, whatever its length.
    #[default]
    Even,
    /// A source's share follows its length.
    Size,
}

impl SourceBalance {
    /// `"size"` is [`SourceBalance::Size`], anything else is
    /// [`SourceBalance::Even`].
    #[must_use]
    pub fn from_name(name: &str) -> Self {
        if name == "size" {
            Self::Size
        } else {
            Self::Even
        }
    }
}

/// How large a vocabulary a corpus of `chars` bytes can support: about one
/// merge per 200 bytes, at least 512.
#[must_use]
pub fn suggested_vocab_size(chars: usize) -> usize {
    hmmly_tokenizer::BASE_VOCAB_SIZE
        .saturating_add(chars / 200)
        .max(512)
}

/// The sources and everything derived from them.
pub struct Corpus {
    sources: HashMap<String, Vec<u32>>,
    cleaned_text: HashMap<String, String>,
    order: Vec<String>,
    flat_cache: Vec<u32>,
    /// `(start, len)` of every source in `flat_cache`, in `order`.
    spans: Vec<(usize, usize)>,
    /// The held-out stream: the end of *every* source, so that held-out loss
    /// measures unseen text of the same kind.
    val_cache: Vec<u32>,
    /// `(start, len)` of every source in `val_cache`, in `order`.
    val_spans: Vec<(usize, usize)>,
    sample_counts: HashMap<String, u64>,
    window_cursors: HashMap<String, WindowCursor>,
    /// Sources still to draw from in the current round.
    rotation: VecDeque<String>,
    last_source: Option<String>,
    last_batch_draws: Vec<BatchDraw>,
    boundary_sample_rate: f32,
    instruction_share: f32,
    subjects: HashMap<String, String>,
    weights: HashMap<String, f32>,
    balance: SourceBalance,
    word_vocab: Option<Arc<HashSet<String>>>,
    dirty: bool,
    tokenizer: Tokenizer,
}

impl Default for Corpus {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for Corpus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Corpus")
            .field("sources", &self.order.len())
            .finish_non_exhaustive()
    }
}

impl Corpus {
    /// An empty corpus with the byte-level tokenizer.
    #[must_use]
    pub fn new() -> Self {
        Self::with_tokenizer(Tokenizer::byte_level())
    }

    /// An empty corpus that encodes with `tokenizer`.
    #[must_use]
    pub fn with_tokenizer(tokenizer: Tokenizer) -> Self {
        Self {
            sources: HashMap::new(),
            cleaned_text: HashMap::new(),
            order: Vec::new(),
            flat_cache: Vec::new(),
            spans: Vec::new(),
            val_cache: Vec::new(),
            val_spans: Vec::new(),
            sample_counts: HashMap::new(),
            window_cursors: HashMap::new(),
            rotation: VecDeque::new(),
            last_source: None,
            last_batch_draws: Vec::new(),
            boundary_sample_rate: DEFAULT_BOUNDARY_SAMPLE_RATE,
            instruction_share: 0.0,
            subjects: HashMap::new(),
            weights: HashMap::new(),
            balance: SourceBalance::Even,
            word_vocab: None,
            dirty: true,
            tokenizer,
        }
    }

    /// The tokenizer every source is encoded with.
    #[must_use]
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Replace the tokenizer and encode every source that has text again.
    ///
    /// # Errors
    ///
    /// The tokenizer's errors; the corpus is then unchanged.
    pub fn set_tokenizer(&mut self, tokenizer: Tokenizer) -> Result<(), TokenizerError> {
        let mut encoded = Vec::with_capacity(self.order.len());
        for id in &self.order {
            if let Some(cleaned) = self.cleaned_text.get(id) {
                let tokens = tokenizer.encode(cleaned, &mut Encoding::Plain)?;
                encoded.push((id.clone(), wrap_with_boundaries(&tokens)));
            }
        }
        self.sources.extend(encoded);
        self.tokenizer = tokenizer;
        self.changed();
        Ok(())
    }

    /// Learn a vocabulary from the loaded sources and encode them with it.
    /// Returns its size, or `None` when there is no text.
    ///
    /// # Errors
    ///
    /// The tokenizer's errors.
    pub fn learn_vocabulary(
        &mut self,
        options: TrainOptions,
        cache: &VocabularyCache,
        report: &mut dyn FnMut(TrainProgress),
    ) -> Result<Option<usize>, TokenizerError> {
        let texts: Vec<&str> = self
            .order
            .iter()
            .filter_map(|id| self.cleaned_text.get(id).map(String::as_str))
            .collect();
        if texts.is_empty() {
            return Ok(None);
        }
        let tokenizer = cache.learn(&texts, options, report)?;
        let size = tokenizer.vocab_size();
        self.set_tokenizer(tokenizer)?;
        Ok(Some(size))
    }

    /// Bytes of cleaned text across every source.
    #[must_use]
    pub fn cleaned_bytes(&self) -> usize {
        self.cleaned_text.values().map(String::len).sum()
    }

    /// One flag per token id: does the corpus contain it?
    #[must_use]
    pub fn seen_tokens(&self) -> Arc<[bool]> {
        let mut seen = vec![false; self.tokenizer.vocab_size()];
        for &id in self.sources.values().flatten() {
            if let Some(flag) = usize::try_from(id).ok().and_then(|i| seen.get_mut(i)) {
                *flag = true;
            }
        }
        seen.into()
    }

    /// Clean, tokenize and store (or replace) one source's text.
    ///
    /// # Errors
    ///
    /// The tokenizer's errors; the corpus is then unchanged.
    pub fn upsert(
        &mut self,
        id: &str,
        raw_text: &str,
        is_html: bool,
    ) -> Result<PreparedStats, TokenizerError> {
        let (cleaned, tokens, stats) = prepare(&self.tokenizer, raw_text, is_html)?;
        self.insert(id, wrap_with_boundaries(&tokens));
        self.cleaned_text.insert(id.to_string(), cleaned);
        Ok(stats)
    }

    /// Store one document that is already tokenized, without its text. The
    /// caller owns the framing (document boundaries).
    pub fn upsert_tokens(&mut self, id: &str, tokens: Vec<u32>) {
        self.cleaned_text.remove(id);
        self.insert(id, tokens);
    }

    fn insert(&mut self, id: &str, tokens: Vec<u32>) {
        if !self.sources.contains_key(id) {
            self.order.push(id.to_string());
        }
        self.sources.insert(id.to_string(), tokens);
        self.changed();
    }

    fn changed(&mut self) {
        self.dirty = true;
        self.word_vocab = None;
    }

    /// Remove a source; `false` if there is none with this id.
    pub fn remove(&mut self, id: &str) -> bool {
        if self.sources.remove(id).is_none() {
            return false;
        }
        self.order.retain(|existing| existing != id);
        self.cleaned_text.remove(id);
        self.subjects.remove(id);
        self.weights.remove(id);
        self.sample_counts.remove(id);
        self.window_cursors.remove(id);
        self.changed();
        true
    }

    /// Number of sources.
    #[must_use]
    pub fn num_sources(&self) -> usize {
        self.sources.len()
    }

    /// Tokens across all sources, boundary tokens included.
    #[must_use]
    pub fn total_tokens(&self) -> usize {
        self.sources.values().map(Vec::len).sum()
    }

    /// A source's text as used for training.
    #[must_use]
    pub fn cleaned_text(&self, id: &str) -> Option<&str> {
        self.cleaned_text.get(id).map(String::as_str)
    }
}

#[cfg(test)]
mod tests;
