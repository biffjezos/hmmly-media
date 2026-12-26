//! Where the records of a library are, and what it already holds.

use std::collections::HashMap;

use crate::{LibraryError, Stored};

/// Most recordings in one library.
const MAX_RECORDS: usize = 100_000;
/// Most metadata of all records together, which the index holds in memory.
const MAX_INDEX_BYTES: usize = 256 * 1024 * 1024;

/// Whether a library has a recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Presence {
    /// Not in it.
    Absent,
    /// The same source file, preprocessed differently.
    OtherPreprocessing,
    /// The same source file and preprocessing.
    Present,
}

/// A record and where it is in the file.
#[derive(Clone, Debug, PartialEq)]
pub struct Placed {
    /// The record.
    pub stored: Stored,
    /// Where it starts.
    pub offset: u64,
}

impl Placed {
    /// The bytes of the whole record in the file.
    #[must_use]
    pub fn record(&self) -> std::ops::Range<u64> {
        self.offset..self.offset + self.stored.record_len()
    }

    /// The bytes of its token file in the file.
    #[must_use]
    pub fn tokens(&self) -> std::ops::Range<u64> {
        let end = self.record().end;
        end - self.stored.tokens_len()..end
    }
}

/// The records of one library in the order of the file.
#[derive(Clone, Debug)]
pub struct Index {
    records: Vec<Placed>,
    /// Source digest to the preprocessing versions of it.
    sources: HashMap<String, Vec<String>>,
    end: u64,
    metadata_bytes: usize,
}

impl Index {
    /// The index of a library of which only the header, `header_len` bytes, is
    /// known.
    #[must_use]
    pub fn new(header_len: usize) -> Self {
        Self {
            records: Vec::new(),
            sources: HashMap::new(),
            end: header_len as u64,
            metadata_bytes: 0,
        }
    }

    /// Take the record that starts at [`Index::end`]; also for one that is being
    /// appended to the file.
    ///
    /// # Errors
    ///
    /// [`LibraryError::Duplicate`] or [`LibraryError::Full`].
    pub fn add(&mut self, stored: Stored) -> Result<(), LibraryError> {
        let entry = stored.entry();
        if self.presence(&entry.source_sha256, &entry.preprocessing) == Presence::Present {
            return Err(LibraryError::Duplicate);
        }
        let metadata_bytes = self.metadata_bytes + stored.metadata_len;
        let end = self.end.checked_add(stored.record_len());
        let Some(end) =
            end.filter(|_| self.records.len() < MAX_RECORDS && metadata_bytes <= MAX_INDEX_BYTES)
        else {
            return Err(LibraryError::Full);
        };
        self.metadata_bytes = metadata_bytes;
        self.sources
            .entry(entry.source_sha256.clone())
            .or_default()
            .push(entry.preprocessing.clone());
        let offset = self.end;
        self.end = end;
        self.records.push(Placed { stored, offset });
        Ok(())
    }

    /// Check that a loaded file of `file_len` bytes ends where its last record
    /// does.
    ///
    /// # Errors
    ///
    /// [`LibraryError::Truncated`].
    pub fn finish(&self, file_len: u64) -> Result<(), LibraryError> {
        if file_len == self.end {
            Ok(())
        } else {
            Err(LibraryError::Truncated)
        }
    }

    /// Where the next record starts.
    #[must_use]
    pub fn end(&self) -> u64 {
        self.end
    }

    /// The records.
    #[must_use]
    pub fn records(&self) -> &[Placed] {
        &self.records
    }

    /// Whether the source file with this digest is in the library, to be asked
    /// before preprocessing it.
    #[must_use]
    pub fn presence(&self, source_sha256: &str, preprocessing: &str) -> Presence {
        match self.sources.get(source_sha256) {
            None => Presence::Absent,
            Some(versions) if versions.iter().any(|v| v == preprocessing) => Presence::Present,
            Some(_) => Presence::OtherPreprocessing,
        }
    }
}
