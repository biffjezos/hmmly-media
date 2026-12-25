//! The versioned manifest of a dataset.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::{DatasetError, refuse};

/// The manifest version written and accepted.
pub const DATASET_MANIFEST_VERSION: u32 = 1;

/// Which part of the dataset an item belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetSplit {
    /// Trained on.
    Train,
    /// Checked during training.
    Validation,
    /// Kept for the end.
    Test,
}

/// One recording.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DatasetItem {
    /// Unique within the dataset.
    pub item_id: String,
    /// SHA-256 of the source audio, in hex.
    pub audio_sha256: String,
    /// Length in milliseconds.
    pub duration_ms: u64,
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Channel count.
    pub channels: u16,
    /// Its part of the dataset.
    pub split: DatasetSplit,
    /// Where it came from, in words.
    pub provenance: String,
    /// The license or permission.
    pub rights_basis: String,
    /// Descriptive values such as `artist_id` or `genre`.
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

impl DatasetItem {
    /// What must stay in one split: the artist, or without one the audio.
    pub(crate) fn group(&self) -> String {
        self.artist().map_or_else(
            || format!("audio:{}", self.audio_sha256.to_ascii_lowercase()),
            |artist| format!("artist:{artist}"),
        )
    }

    fn artist(&self) -> Option<String> {
        self.metadata
            .get("artist_id")
            .map(|value| value.trim().to_lowercase())
            .filter(|value| !value.is_empty())
    }
}

/// A dataset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DatasetManifest {
    /// [`DATASET_MANIFEST_VERSION`].
    pub manifest_version: u32,
    /// 1 to 128 ASCII letters, digits, `-`, `_` or `.`.
    pub dataset_id: String,
    /// What it is.
    pub description: String,
    /// The recordings.
    pub items: Vec<DatasetItem>,
}

impl DatasetManifest {
    /// Keep the items already stored for this dataset.
    ///
    /// # Errors
    ///
    /// An item ID already belongs to different audio.
    pub fn add_stored_items(&mut self, stored: DatasetManifest) -> Result<(), DatasetError> {
        for old in stored.items {
            match self.items.iter().find(|item| item.item_id == old.item_id) {
                None => self.items.push(old),
                Some(new) if new.audio_sha256.eq_ignore_ascii_case(&old.audio_sha256) => {}
                Some(_) => {
                    return refuse(format!(
                        "Item ID '{}' already belongs to different audio in this dataset. Rename the new item.",
                        old.item_id
                    ));
                }
            }
        }
        Ok(())
    }

    /// Check what every stored dataset must satisfy. It may still be too small
    /// to train on.
    ///
    /// # Errors
    ///
    /// The first rule broken.
    pub fn validate(&self) -> Result<(), DatasetError> {
        if self.manifest_version != DATASET_MANIFEST_VERSION {
            return refuse(format!(
                "Unsupported dataset manifest version {} (supported: {DATASET_MANIFEST_VERSION}).",
                self.manifest_version
            ));
        }
        if !valid_identifier(&self.dataset_id) {
            return refuse("Dataset ID must be 1..128 ASCII letters, digits, '-' '_' or '.'.");
        }
        if self.description.trim().is_empty() {
            return refuse("Dataset description must not be empty.");
        }
        if self.items.is_empty() {
            return refuse("Dataset must contain at least one audio item.");
        }

        let mut ids = HashSet::new();
        let mut hashes = HashMap::new();
        let mut artists = HashMap::new();
        for item in &self.items {
            check_item(item)?;
            if !ids.insert(item.item_id.as_str()) {
                return refuse(format!("Duplicate dataset item ID '{}'.", item.item_id));
            }
            let digest = item.audio_sha256.to_ascii_lowercase();
            if hashes
                .insert(digest, item.split)
                .is_some_and(|split| split != item.split)
            {
                return refuse(format!(
                    "Duplicate audio content appears in multiple splits (item '{}').",
                    item.item_id
                ));
            }
            if let Some(artist) = item.artist()
                && artists
                    .insert(artist, item.split)
                    .is_some_and(|split| split != item.split)
            {
                return refuse(format!(
                    "Artist appears in multiple dataset splits (item '{}'); keep each artist in one split.",
                    item.item_id
                ));
            }
        }
        Ok(())
    }

    /// [`Self::validate`], and enough to train on: all three splits from at
    /// least three artists or recordings.
    ///
    /// # Errors
    ///
    /// The first rule broken.
    pub fn validate_for_training(&self) -> Result<(), DatasetError> {
        self.validate()?;
        let splits: HashSet<_> = self.items.iter().map(|item| item.split).collect();
        let groups: HashSet<_> = self.items.iter().map(DatasetItem::group).collect();
        for required in [
            DatasetSplit::Train,
            DatasetSplit::Validation,
            DatasetSplit::Test,
        ] {
            if !splits.contains(&required) {
                return refuse(format!(
                    "Training requires train, validation and test splits. Dataset is missing the {required:?} split. At least three independent artist/audio groups are needed; you can upload fewer files now and add more before training."
                ));
            }
        }
        if groups.len() < 3 {
            return refuse(
                "Training requires at least three independent artist/audio groups to populate train, validation and test without leakage. Your files are safely uploaded; add recordings from more artists before starting training.",
            );
        }
        Ok(())
    }
}

/// The rules an item must satisfy on its own.
fn check_item(item: &DatasetItem) -> Result<(), DatasetError> {
    let id = &item.item_id;
    let broken = if !valid_identifier(id) {
        return refuse(format!("Invalid dataset item ID '{id}'."));
    } else if item.audio_sha256.len() != 64
        || !item.audio_sha256.bytes().all(|b| b.is_ascii_hexdigit())
    {
        "has an invalid SHA-256 digest"
    } else if item.duration_ms == 0 || item.duration_ms > 60 * 60 * 1000 {
        "duration must be in 1..3600000 ms"
    } else if !(8000..=192_000).contains(&item.sample_rate) {
        "sample rate is outside 8000..192000 Hz"
    } else if !(1..=2).contains(&item.channels) {
        "channel count must be 1 or 2"
    } else if item.provenance.trim().is_empty() {
        "is missing source provenance"
    } else if item.rights_basis.trim().is_empty() {
        "is missing its rights/license basis"
    } else {
        return Ok(());
    };
    refuse(format!("Item '{id}' {broken}."))
}

fn valid_identifier(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value != "."
        && value != ".."
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}
