//! An audio dataset for training: its manifest, what a file name says about a
//! recording, the train, validation and test split, and the conditioning
//! values.
//!
//! Only metadata is handled: no audio is read and no ownership is verified.
//! Rights are what the uploader declares.

use std::fmt;

mod conditioning;
mod filename;
mod manifest;
mod split;

pub use conditioning::conditioning;
pub use filename::{FilenameKind, clean_stem, parse_filename_metadata};
pub use manifest::{DATASET_MANIFEST_VERSION, DatasetItem, DatasetManifest, DatasetSplit};
pub use split::assign_splits;

/// Why something was refused, in words for the person who uploaded it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DatasetError(String);

impl fmt::Display for DatasetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DatasetError {}

fn refuse<T>(reason: impl Into<String>) -> Result<T, DatasetError> {
    Err(DatasetError(reason.into()))
}
