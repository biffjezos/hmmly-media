//! How much text there is, of what kind, and how much of it was drawn.

use std::collections::HashSet;
use std::sync::Arc;

use hmmly_text::source_kind::{SourceKind, classify};

use crate::Corpus;

/// One source's part of the corpus and how often training drew from it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceStats {
    /// The source.
    pub id: String,
    /// Tokens in the training stream.
    pub train_tokens: usize,
    /// Tokens held out.
    pub held_out_tokens: usize,
    /// Windows drawn from it.
    pub sampled: u64,
}

/// Comparable words: lowercased, without the punctuation around them.
#[must_use]
pub fn words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
                .to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

/// `value` as `f32`, saturating above `u32::MAX`.
pub(crate) fn to_f32(value: usize) -> f32 {
    let [a, b, c, d] = u32::try_from(value).unwrap_or(u32::MAX).to_be_bytes();
    f32::from(u16::from_be_bytes([a, b])) * 65_536.0 + f32::from(u16::from_be_bytes([c, d]))
}

impl Corpus {
    /// Every distinct word of the sources, as [`words`] splits them.
    pub fn word_vocabulary(&mut self) -> Arc<HashSet<String>> {
        let texts = &self.cleaned_text;
        Arc::clone(
            self.word_vocab
                .get_or_insert_with(|| Arc::new(texts.values().flat_map(|t| words(t)).collect())),
        )
    }

    /// Characters of cleaned text across every source.
    #[must_use]
    pub fn total_chars(&self) -> usize {
        self.cleaned_text.values().map(|t| t.chars().count()).sum()
    }

    /// Bytes of cleaned text per token; 0 for an empty corpus.
    #[must_use]
    pub fn bytes_per_token(&self) -> f32 {
        let tokens = self.total_tokens();
        if tokens == 0 {
            0.0
        } else {
            to_f32(self.cleaned_bytes()) / to_f32(tokens)
        }
    }

    /// Tokens of each kind of writing, largest first.
    #[must_use]
    pub fn mix(&self) -> Vec<(SourceKind, usize)> {
        let mut totals: Vec<(SourceKind, usize)> = Vec::new();
        for id in &self.order {
            let (Some(text), Some(tokens)) = (self.cleaned_text.get(id), self.sources.get(id))
            else {
                continue;
            };
            let kind = classify(text);
            match totals.iter_mut().find(|(k, _)| *k == kind) {
                Some((_, count)) => *count += tokens.len(),
                None => totals.push((kind, tokens.len())),
            }
        }
        totals.sort_by_key(|total| std::cmp::Reverse(total.1));
        totals
    }

    /// Token counts and draws of every source, in the order they were added.
    pub fn per_source_stats(&mut self) -> Vec<SourceStats> {
        self.rebuild_flat_if_needed();
        self.order
            .iter()
            .zip(&self.spans)
            .zip(&self.val_spans)
            .map(
                |((id, &(_, train_tokens)), &(_, held_out_tokens))| SourceStats {
                    id: id.clone(),
                    train_tokens,
                    held_out_tokens,
                    sampled: self.sample_counts.get(id).copied().unwrap_or(0),
                },
            )
            .collect()
    }

    /// Restore a stored draw count; ignored for an unknown source.
    pub fn set_sample_count(&mut self, id: &str, count: u64) {
        if self.sources.contains_key(id) {
            self.sample_counts.insert(id.to_string(), count);
        }
    }
}
