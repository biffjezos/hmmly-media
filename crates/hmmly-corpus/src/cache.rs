//! Keeping learned vocabularies, so the same text is not counted twice.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Mutex, MutexGuard, PoisonError};

use hmmly_tokenizer::{Tokenizer, TokenizerError, TrainOptions, TrainProgress};

/// How many vocabularies are kept.
const ENTRIES: usize = 4;

/// What a vocabulary was learned from.
#[derive(PartialEq)]
struct Key {
    fingerprint: u64,
    bytes: usize,
    texts: usize,
    options: TrainOptions,
}

impl Key {
    fn of(texts: &[&str], options: TrainOptions) -> Self {
        let mut hasher = DefaultHasher::new();
        for text in texts {
            text.hash(&mut hasher);
        }
        Self {
            fingerprint: hasher.finish(),
            bytes: texts.iter().map(|t| t.len()).sum(),
            texts: texts.len(),
            options,
        }
    }
}

/// Vocabularies already learned, the newest few. Whoever learns vocabularies
/// owns one and passes it to every call.
#[derive(Default)]
pub struct VocabularyCache {
    entries: Mutex<Vec<(Key, Vec<u8>)>>,
}

impl std::fmt::Debug for VocabularyCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VocabularyCache").finish_non_exhaustive()
    }
}

impl VocabularyCache {
    /// An empty cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn entries(&self) -> MutexGuard<'_, Vec<(Key, Vec<u8>)>> {
        // Entries are replaced whole, so a poisoned lock holds valid data.
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The vocabulary for exactly these texts and options: the kept one, or a
    /// newly learned one.
    pub(crate) fn learn(
        &self,
        texts: &[&str],
        options: TrainOptions,
        report: &mut dyn FnMut(TrainProgress),
    ) -> Result<Tokenizer, TokenizerError> {
        let key = Key::of(texts, options);
        let kept = self
            .entries()
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, bytes)| bytes.clone());
        if let Some(bytes) = kept {
            return Tokenizer::from_bytes(&bytes);
        }
        let tokenizer = Tokenizer::train(texts, options, report)?;
        let mut entries = self.entries();
        entries.retain(|(k, _)| *k != key);
        if entries.len() >= ENTRIES {
            entries.remove(0);
        }
        entries.push((key, tokenizer.to_bytes()));
        Ok(tokenizer)
    }
}

#[cfg(test)]
mod tests {
    use hmmly_tokenizer::TokenizerKind;

    use super::*;

    fn bpe(vocab_size: usize) -> TrainOptions {
        TrainOptions {
            kind: TokenizerKind::Bpe,
            vocab_size,
        }
    }

    fn reports(cache: &VocabularyCache, size: usize) -> usize {
        let text = "the quick brown fox jumps over the lazy dog ".repeat(40);
        let mut reports = 0;
        cache
            .learn(&[text.as_str()], bpe(size), &mut |_| reports += 1)
            .unwrap();
        reports
    }

    #[test]
    fn the_same_text_and_options_are_not_counted_again() {
        let cache = VocabularyCache::new();
        assert!(reports(&cache, 300) > 0);
        assert_eq!(reports(&cache, 300), 0);
        assert!(reports(&cache, 280) > 0);
        assert!(reports(&VocabularyCache::new(), 300) > 0);
    }

    #[test]
    fn only_the_newest_are_kept() {
        let cache = VocabularyCache::new();
        for size in 270..=270 + ENTRIES {
            reports(&cache, size);
        }
        assert_eq!(cache.entries().len(), ENTRIES);
        assert!(reports(&cache, 270) > 0);
    }

    #[test]
    fn the_key_tells_texts_and_options_apart() {
        let a = Key::of(&["ab", "c"], bpe(300));
        assert!(a == Key::of(&["ab", "c"], bpe(300)));
        assert!(a != Key::of(&["abc"], bpe(300)));
        assert!(a != Key::of(&["ab", "d"], bpe(300)));
        assert!(a != Key::of(&["ab", "c"], bpe(301)));
    }
}
