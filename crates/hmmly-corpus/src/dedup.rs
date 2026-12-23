//! Finding sources whose text repeats an earlier one.

use std::collections::HashSet;

use crate::Corpus;

impl Corpus {
    /// Ids of sources whose cleaned text equals an earlier source's. Reported,
    /// not removed: which copy to keep is the user's call.
    #[must_use]
    pub fn duplicate_sources(&self) -> Vec<String> {
        let mut seen = HashSet::new();
        self.order
            .iter()
            .filter(|id| {
                self.cleaned_text
                    .get(*id)
                    .is_some_and(|text| !seen.insert(text.as_str()))
            })
            .cloned()
            .collect()
    }
}
