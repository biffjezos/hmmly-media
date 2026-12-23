//! Drawing batches.
//!
//! Training batches ([`Corpus::sample_batch`]) take every non-overlapping window
//! of a source once before repeating any, and alternate between sources.
//! Held-out and probe batches are fixed, so that two measurements differ only
//! because the model changed. No window crosses from one source into another.

use std::collections::HashMap;
use std::fmt;

use hmmly_instruct::request_for_text;
use hmmly_random::RandomSource;
use hmmly_tokenizer::BOS;

use crate::{Corpus, SourceBalance};

/// Input and target windows, row-major `batch_size * context_len`; each target
/// is its input shifted by one token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Batch {
    /// Token ids in.
    pub inputs: Vec<u32>,
    /// Token ids expected out.
    pub targets: Vec<u32>,
    /// Windows in the batch.
    pub batch_size: usize,
    /// Tokens per window.
    pub context_len: usize,
}

/// One window the last [`Corpus::sample_batch`] drew.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchDraw {
    /// The source it came from.
    pub source_id: String,
    /// The start of its text.
    pub excerpt: String,
}

/// Why stored window progress was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProgressError {
    /// No source with this id.
    UnknownSource,
    /// More slots than the source has windows, a slot out of range or a slot
    /// listed twice.
    InvalidSlots,
}

impl fmt::Display for ProgressError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownSource => write!(f, "no source with this id"),
            Self::InvalidSlots => write!(f, "the stored window list does not fit the source"),
        }
    }
}

impl std::error::Error for ProgressError {}

/// One source's shuffled pass over its windows.
#[derive(Debug, Clone, Default)]
pub(crate) struct WindowCursor {
    /// Windows the source had when the pass started.
    slots: usize,
    /// Slots still to draw, the next one last.
    remaining: Vec<usize>,
}

impl WindowCursor {
    /// The next slot, starting a newly shuffled pass when this one is used up
    /// or the source has changed size.
    fn next(&mut self, slots: usize, random: &mut dyn RandomSource) -> usize {
        if self.slots != slots || self.remaining.is_empty() {
            self.slots = slots;
            self.remaining = (0..slots).collect();
            shuffle(&mut self.remaining, random);
        }
        self.remaining.pop().unwrap_or(0)
    }
}

/// A draw below `n`, kept in range whatever the source returns.
fn below(random: &mut dyn RandomSource, n: usize) -> usize {
    random.below(n).unwrap_or(0).min(n.saturating_sub(1))
}

fn shuffle<T>(items: &mut [T], random: &mut dyn RandomSource) {
    for i in (1..items.len()).rev() {
        items.swap(i, below(random, i + 1));
    }
}

/// Windows a span of `len` tokens holds; `len` must exceed `context_len`.
fn window_count(len: usize, context_len: usize) -> usize {
    (len - context_len - 1) / context_len + 1
}

/// `count` windows spread evenly over the sources of one stream, the same on
/// every call.
fn fixed_windows(
    stream: &[u32],
    spans: &[(usize, usize)],
    count: usize,
    context_len: usize,
) -> Option<Batch> {
    let usable: Vec<(usize, usize)> = spans
        .iter()
        .copied()
        .filter(|&(_, len)| len.saturating_sub(1) > context_len)
        .collect();
    if count == 0 || context_len == 0 || usable.is_empty() {
        return None;
    }
    let total: usize = usable.iter().map(|&(_, len)| len - context_len - 1).sum();
    let mut inputs = Vec::new();
    let mut targets = Vec::new();
    for i in 0..count {
        let mut offset = i.saturating_mul(total) / count;
        let mut start = usable[0].0;
        for &(base, len) in &usable {
            let room = len - context_len - 1;
            if offset < room {
                start = base + offset;
                break;
            }
            offset -= room;
        }
        let window = &stream[start..=start + context_len];
        inputs.extend_from_slice(&window[..context_len]);
        targets.extend_from_slice(&window[1..]);
    }
    Some(Batch {
        inputs,
        targets,
        batch_size: count,
        context_len,
    })
}

/// Tokens of a window shown in its excerpt.
const EXCERPT_TOKENS: usize = 48;

impl Corpus {
    /// A fixed set of windows of the held-out text.
    pub fn validation_batch(&mut self, count: usize, context_len: usize) -> Option<Batch> {
        self.rebuild_flat_if_needed();
        fixed_windows(&self.val_cache, &self.val_spans, count, context_len)
    }

    /// A fixed set of windows of the *training* text, drawn as the held-out set
    /// is, so that the two losses can be compared.
    pub fn training_probe_batch(&mut self, count: usize, context_len: usize) -> Option<Batch> {
        self.rebuild_flat_if_needed();
        fixed_windows(&self.flat_cache, &self.spans, count, context_len)
    }

    /// Windows at random places of the held-out stream.
    pub fn sample_validation_batch(
        &mut self,
        batch_size: usize,
        context_len: usize,
        random: &mut dyn RandomSource,
    ) -> Option<Batch> {
        if context_len == 0 || batch_size == 0 || !self.can_validate(context_len) {
            return None;
        }
        let starts = self.val_cache.len() - context_len;
        let mut inputs = Vec::new();
        let mut targets = Vec::new();
        for _ in 0..batch_size {
            let start = below(random, starts);
            let window = &self.val_cache[start..=start + context_len];
            inputs.extend_from_slice(&window[..context_len]);
            targets.extend_from_slice(&window[1..]);
        }
        Some(Batch {
            inputs,
            targets,
            batch_size,
            context_len,
        })
    }

    /// Source id to `(start in the training stream, window count)`.
    fn usable_sources(&self, context_len: usize) -> HashMap<String, (usize, usize)> {
        self.order
            .iter()
            .zip(&self.spans)
            .filter(|&(_, &(_, len))| len > context_len)
            .map(|(id, &(base, len))| (id.clone(), (base, window_count(len, context_len))))
            .collect()
    }

    /// Draw a training batch. A share of the windows
    /// ([`Corpus::set_boundary_sample_rate`]) is a source's opening.
    pub fn sample_batch(
        &mut self,
        batch_size: usize,
        context_len: usize,
        random: &mut dyn RandomSource,
    ) -> Option<Batch> {
        self.rebuild_flat_if_needed();
        if context_len == 0 {
            return None;
        }
        let usable = self.usable_sources(context_len);
        if usable.is_empty() {
            return None;
        }
        self.rotation.retain(|id| usable.contains_key(id));
        let mut inputs = Vec::new();
        let mut targets = Vec::new();
        self.last_batch_draws.clear();
        for _ in 0..batch_size {
            let Some(id) = self.next_source(&usable, random) else {
                break;
            };
            let Some(&(base, slots)) = usable.get(&id) else {
                break;
            };
            let slot = if random.unit() < self.boundary_sample_rate {
                0
            } else {
                self.window_cursors
                    .entry(id.clone())
                    .or_default()
                    .next(slots, random)
            };
            let start = base + slot * context_len;
            let Some(body) = self.flat_cache.get(start..=start + context_len) else {
                self.last_source = Some(id);
                continue;
            };
            *self.sample_counts.entry(id.clone()).or_default() += 1;
            // Draw only when the share is on.
            let framed = (self.instruction_share > 0.0 && random.unit() < self.instruction_share)
                .then(|| self.instruction_window(&id, body))
                .flatten();
            let window = framed.as_deref().unwrap_or(body);
            let excerpt = self
                .tokenizer
                .decode(&window[..EXCERPT_TOKENS.min(context_len)])
                .unwrap_or_default();
            inputs.extend_from_slice(&window[..context_len]);
            targets.extend_from_slice(&window[1..]);
            self.last_batch_draws.push(BatchDraw {
                source_id: id.clone(),
                excerpt,
            });
            self.last_source = Some(id);
        }
        let batch_size = inputs.len() / context_len;
        (batch_size > 0).then_some(Batch {
            inputs,
            targets,
            batch_size,
            context_len,
        })
    }

    /// `body` as an instruction example of the same length, or `None` when the
    /// instruction does not fit or the tokens cannot be read as text.
    fn instruction_window(&self, id: &str, body: &[u32]) -> Option<Vec<u32>> {
        let text = self.tokenizer.decode(body).ok()?;
        let request = request_for_text(&text, self.subjects.get(id).map(String::as_str));
        let mut window = request.to_prompt_tokens(&self.tokenizer).ok()?;
        // The prompt starts the document; a source's first window does too.
        window.extend_from_slice(&body[usize::from(body.first() == Some(&BOS))..]);
        window.truncate(body.len());
        (window.len() == body.len()).then_some(window)
    }

    /// Where the next window comes from: the shuffled rotation when every
    /// source counts the same, otherwise a draw by weight.
    fn next_source(
        &mut self,
        usable: &HashMap<String, (usize, usize)>,
        random: &mut dyn RandomSource,
    ) -> Option<String> {
        let all_even = self
            .weights
            .values()
            .all(|w| w.to_bits() == 1.0_f32.to_bits());
        if self.balance == SourceBalance::Even && all_even {
            if self.rotation.is_empty() {
                self.refill_rotation(usable, random);
            }
            return self.rotation.pop_front();
        }
        let mut ids: Vec<&String> = usable.keys().collect();
        ids.sort_unstable();
        let share = |id: &String| -> f64 {
            let weight = f64::from(self.weights.get(id).copied().unwrap_or(1.0));
            match self.balance {
                SourceBalance::Even => weight,
                SourceBalance::Size => {
                    weight * f64::from(u32::try_from(usable[id].1).unwrap_or(u32::MAX))
                }
            }
        };
        let total: f64 = ids.iter().map(|id| share(id)).sum();
        if total <= 0.0 {
            return None;
        }
        let mut at = f64::from(random.unit()) * total;
        for id in &ids {
            let share = share(id);
            if at < share {
                return Some((*id).clone());
            }
            at -= share;
        }
        ids.iter()
            .rev()
            .find(|id| share(id) > 0.0)
            .map(|id| (*id).clone())
    }

    /// One entry per usable source, shuffled, not starting with the source the
    /// last round ended on.
    fn refill_rotation(
        &mut self,
        usable: &HashMap<String, (usize, usize)>,
        random: &mut dyn RandomSource,
    ) {
        let mut ids: Vec<String> = usable.keys().cloned().collect();
        ids.sort_unstable();
        shuffle(&mut ids, random);
        if ids.len() > 1 && self.last_source.as_ref() == Some(&ids[0]) {
            ids.swap(0, 1);
        }
        self.rotation = ids.into();
    }

    /// The windows of the latest [`Corpus::sample_batch`], in draw order.
    #[must_use]
    pub fn last_batch_draws(&self) -> &[BatchDraw] {
        &self.last_batch_draws
    }

    /// The slots a source still has to draw in its current pass, the next one
    /// last; `None` before its first draw. Store it to resume the pass later.
    #[must_use]
    pub fn window_progress(&self, id: &str) -> Option<&[usize]> {
        self.window_cursors.get(id).map(|c| c.remaining.as_slice())
    }

    /// Resume a pass from [`Corpus::window_progress`] for windows of
    /// `context_len` tokens. The list is checked before anything is stored.
    ///
    /// # Errors
    ///
    /// See [`ProgressError`].
    pub fn set_window_progress(
        &mut self,
        id: &str,
        context_len: usize,
        remaining: &[usize],
    ) -> Result<(), ProgressError> {
        if !self.sources.contains_key(id) {
            return Err(ProgressError::UnknownSource);
        }
        self.rebuild_flat_if_needed();
        let slots = self
            .order
            .iter()
            .zip(&self.spans)
            .find(|(source, _)| *source == id)
            .map_or(0, |(_, &(_, len))| {
                if context_len == 0 || len <= context_len {
                    0
                } else {
                    window_count(len, context_len)
                }
            });
        if remaining.len() > slots || remaining.iter().any(|&slot| slot >= slots) {
            return Err(ProgressError::InvalidSlots);
        }
        let mut listed = vec![false; slots];
        for &slot in remaining {
            if std::mem::replace(&mut listed[slot], true) {
                return Err(ProgressError::InvalidSlots);
            }
        }
        self.window_cursors.insert(
            id.to_string(),
            WindowCursor {
                slots,
                remaining: remaining.to_vec(),
            },
        );
        Ok(())
    }

    /// Share of training windows that start at a source's beginning.
    #[must_use]
    pub fn boundary_sample_rate(&self) -> f32 {
        self.boundary_sample_rate
    }

    /// Set that share, clamped to `0..=1`; a value that is not a number is
    /// ignored.
    pub fn set_boundary_sample_rate(&mut self, rate: f32) {
        if !rate.is_nan() {
            self.boundary_sample_rate = rate.clamp(0.0, 1.0);
        }
    }

    /// Share of training windows served as instruction examples.
    #[must_use]
    pub fn instruction_share(&self) -> f32 {
        self.instruction_share
    }

    /// Set that share, clamped to `0..=1`; a value that is not a number is
    /// ignored.
    pub fn set_instruction_share(&mut self, share: f32) {
        if !share.is_nan() {
            self.instruction_share = share.clamp(0.0, 1.0);
        }
    }

    /// How often this source is drawn relative to others; 1 is the default, 0
    /// keeps it out. Negative or non-finite values reset it to 1.
    pub fn set_weight(&mut self, id: &str, weight: f32) {
        if weight.is_finite() && weight >= 0.0 {
            self.weights.insert(id.to_string(), weight);
        } else {
            self.weights.remove(id);
        }
    }

    /// How windows are shared out among sources.
    #[must_use]
    pub fn balance(&self) -> SourceBalance {
        self.balance
    }

    /// Change how windows are shared out.
    pub fn set_balance(&mut self, balance: SourceBalance) {
        self.balance = balance;
    }

    /// The subject of this source's instruction lines; empty clears it.
    pub fn set_subject(&mut self, id: &str, subject: &str) {
        if subject.trim().is_empty() {
            self.subjects.remove(id);
        } else {
            self.subjects
                .insert(id.to_string(), subject.trim().to_string());
        }
    }
}
