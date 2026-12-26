//! A recording library: preprocessed recordings in one file, to be loaded again
//! instead of preprocessing them anew.
//!
//! The file is a header (the magic `HMLIB001`, the length of the name as `u32`
//! little-endian, the name) followed by records. A record is the length of its
//! metadata (`u32`, little-endian), the metadata as JSON and one whole
//! `FSCODEC1` token file. There is no index and nothing after the last record,
//! and there is one version.
//!
//! Nothing here reads or writes files: the caller hands over the bytes, piece by
//! piece, so a large library is never held whole in memory.
//!
//! - **Write:** [`header`] once, then [`record`] for each recording. Appending a
//!   record to a file is all it takes to add one.
//! - **Load:** [`read_header`] on the first [`MAX_HEADER_BYTES`], then for each
//!   record [`metadata_len`], [`Stored::read`] and [`Index::add`], skipping the
//!   tokens; [`Index::finish`] with the file's size.
//! - **Use:** [`Stored::tokens`] on the bytes of one record's tokens.
//! - **Remove:** write the header and the [`Placed::record`] ranges to keep.
//!
//! A loaded file is untrusted: sizes and counts are bounded, and the tokens are
//! checked against their digest. A digest shows damage, not who wrote the file.

use std::collections::BTreeMap;
use std::fmt;
use std::fmt::Write as _;

use hmmly_codec_tokens::{CODEBOOKS, MAX_FRAMES, TokenError, TokenFile};
use hmmly_dataset::{DatasetItem, DatasetSplit};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

mod index;

pub use index::{Index, Placed, Presence};

const MAGIC: &[u8; 8] = b"HMLIB001";
/// Longest library name, in bytes.
pub const MAX_NAME_BYTES: usize = 256;
/// Longest header, in bytes: what to read first.
pub const MAX_HEADER_BYTES: usize = 12 + MAX_NAME_BYTES;
/// Longest metadata of one record, in bytes.
pub const MAX_METADATA_BYTES: usize = 64 * 1024;
/// Longest preprocessing version, in bytes.
pub const MAX_PREPROCESSING_BYTES: usize = 128;
/// Longest token file of one record, in bytes.
pub const MAX_TOKEN_BYTES: u64 =
    (12 + hmmly_codec_tokens::MAX_HEADER_BYTES + MAX_FRAMES * CODEBOOKS * 2) as u64;

/// Why something was refused.
#[derive(Debug)]
pub enum LibraryError {
    /// Not a recording library.
    Magic,
    /// The file ends inside its header or a record.
    Truncated,
    /// A name that is empty, too long or not UTF-8.
    Name,
    /// Metadata that is too long, not the expected JSON, or holds a value that
    /// is not allowed.
    Metadata,
    /// Tokens longer than [`MAX_TOKEN_BYTES`].
    TooLarge,
    /// Tokens that do not have the length or digest the metadata says.
    Digest,
    /// The token file is invalid.
    Tokens(TokenError),
    /// The library already has this source with this preprocessing.
    Duplicate,
    /// More recordings or metadata than one library may hold.
    Full,
}

impl fmt::Display for LibraryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Magic => f.write_str("not a recording library"),
            Self::Truncated => f.write_str("the library file is cut off"),
            Self::Name => f.write_str("invalid library name"),
            Self::Metadata => f.write_str("invalid metadata of a recording"),
            Self::TooLarge => f.write_str("the tokens of a recording are too large"),
            Self::Digest => f.write_str("the tokens of a recording are damaged"),
            Self::Tokens(error) => error.fmt(f),
            Self::Duplicate => f.write_str("the recording is already in the library"),
            Self::Full => f.write_str("the library is full"),
        }
    }
}

impl std::error::Error for LibraryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Tokens(error) => Some(error),
            _ => None,
        }
    }
}

/// What is known about one recording.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    /// SHA-256 of the original file's bytes, 64 lowercase hex digits.
    pub source_sha256: String,
    /// What preprocessed it; 1 to [`MAX_PREPROCESSING_BYTES`] bytes.
    pub preprocessing: String,
    /// The original file's name.
    pub filename: String,
    /// Who performs.
    pub artist: String,
    /// Its title.
    pub title: String,
    /// Its part of the dataset.
    pub split: DatasetSplit,
    /// Length in milliseconds.
    pub duration_ms: u64,
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Channel count.
    pub channels: u16,
    /// Where it came from, in words.
    pub provenance: String,
    /// The license or permission.
    pub rights_basis: String,
    /// Descriptive values such as `artist_id` or `genre`.
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

impl Entry {
    /// The recording as an item of a dataset manifest, under `item_id`.
    #[must_use]
    pub fn item(&self, item_id: String) -> DatasetItem {
        DatasetItem {
            item_id,
            audio_sha256: self.source_sha256.clone(),
            duration_ms: self.duration_ms,
            sample_rate: self.sample_rate,
            channels: self.channels,
            split: self.split,
            provenance: self.provenance.clone(),
            rights_basis: self.rights_basis.clone(),
            metadata: self.metadata.clone(),
        }
    }
}

/// The metadata of a record as it is stored.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Metadata {
    entry: Entry,
    tokens_len: u64,
    tokens_sha256: String,
}

/// A record read from a library, without its tokens.
#[derive(Clone, Debug, PartialEq)]
pub struct Stored {
    metadata: Metadata,
    metadata_len: usize,
}

impl Stored {
    /// The record whose metadata is `bytes`, all [`metadata_len`] of them.
    ///
    /// # Errors
    ///
    /// [`LibraryError::Metadata`] or [`LibraryError::TooLarge`].
    pub fn read(bytes: &[u8]) -> Result<Self, LibraryError> {
        if bytes.len() > MAX_METADATA_BYTES {
            return Err(LibraryError::Metadata);
        }
        let metadata: Metadata =
            serde_json::from_slice(bytes).map_err(|_| LibraryError::Metadata)?;
        check(&metadata.entry)?;
        if !is_sha256(&metadata.tokens_sha256) {
            return Err(LibraryError::Metadata);
        }
        if metadata.tokens_len > MAX_TOKEN_BYTES {
            return Err(LibraryError::TooLarge);
        }
        Ok(Self {
            metadata,
            metadata_len: bytes.len(),
        })
    }

    /// What is known about the recording.
    #[must_use]
    pub fn entry(&self) -> &Entry {
        &self.metadata.entry
    }

    /// Length of the token file, in bytes.
    #[must_use]
    pub fn tokens_len(&self) -> u64 {
        self.metadata.tokens_len
    }

    /// SHA-256 of the token file, 64 lowercase hex digits.
    #[must_use]
    pub fn tokens_sha256(&self) -> &str {
        &self.metadata.tokens_sha256
    }

    /// Length of the whole record, in bytes.
    #[must_use]
    pub fn record_len(&self) -> u64 {
        4 + self.metadata_len as u64 + self.metadata.tokens_len
    }

    /// The tokens, from the bytes of this record's token file.
    ///
    /// # Errors
    ///
    /// [`LibraryError::Digest`] or [`LibraryError::Tokens`].
    pub fn tokens(&self, bytes: &[u8]) -> Result<TokenFile, LibraryError> {
        if bytes.len() as u64 != self.metadata.tokens_len
            || sha256(bytes) != self.metadata.tokens_sha256
        {
            return Err(LibraryError::Digest);
        }
        TokenFile::read(bytes).map_err(LibraryError::Tokens)
    }
}

/// The header of a library called `name`.
///
/// # Errors
///
/// [`LibraryError::Name`].
pub fn header(name: &str) -> Result<Vec<u8>, LibraryError> {
    let length = u32::try_from(name.len())
        .ok()
        .filter(|_| !name.is_empty() && name.len() <= MAX_NAME_BYTES)
        .ok_or(LibraryError::Name)?;
    Ok([&MAGIC[..], &length.to_le_bytes(), name.as_bytes()].concat())
}

/// The name and the length of the header, from the start of a library: its first
/// [`MAX_HEADER_BYTES`], or all of a shorter file.
///
/// # Errors
///
/// [`LibraryError::Magic`], [`LibraryError::Truncated`] or
/// [`LibraryError::Name`].
pub fn read_header(start: &[u8]) -> Result<(String, usize), LibraryError> {
    let rest = start.strip_prefix(MAGIC).ok_or(LibraryError::Magic)?;
    let (length, rest) = rest
        .split_first_chunk::<4>()
        .ok_or(LibraryError::Truncated)?;
    let length = usize::try_from(u32::from_le_bytes(*length))
        .ok()
        .filter(|&l| l > 0 && l <= MAX_NAME_BYTES)
        .ok_or(LibraryError::Name)?;
    let name = rest.get(..length).ok_or(LibraryError::Truncated)?;
    let name = std::str::from_utf8(name).map_err(|_| LibraryError::Name)?;
    Ok((name.to_owned(), 12 + length))
}

/// The length of a record's metadata, from the record's first four bytes.
///
/// # Errors
///
/// [`LibraryError::Metadata`] for a length of zero or above
/// [`MAX_METADATA_BYTES`].
pub fn metadata_len(start: [u8; 4]) -> Result<usize, LibraryError> {
    usize::try_from(u32::from_le_bytes(start))
        .ok()
        .filter(|&l| l > 0 && l <= MAX_METADATA_BYTES)
        .ok_or(LibraryError::Metadata)
}

/// The record of one recording, to be written after the header or the last
/// record.
///
/// # Errors
///
/// [`LibraryError::Metadata`], [`LibraryError::TooLarge`] or
/// [`LibraryError::Tokens`].
pub fn record(entry: &Entry, tokens: &TokenFile) -> Result<Vec<u8>, LibraryError> {
    check(entry)?;
    let mut file = Vec::new();
    tokens.write(&mut file).map_err(LibraryError::Tokens)?;
    let metadata = Metadata {
        entry: entry.clone(),
        tokens_len: file.len() as u64,
        tokens_sha256: sha256(&file),
    };
    if metadata.tokens_len > MAX_TOKEN_BYTES {
        return Err(LibraryError::TooLarge);
    }
    let metadata = serde_json::to_vec(&metadata).map_err(|_| LibraryError::Metadata)?;
    let length = u32::try_from(metadata.len())
        .ok()
        .filter(|_| metadata.len() <= MAX_METADATA_BYTES)
        .ok_or(LibraryError::Metadata)?;
    Ok([&length.to_le_bytes()[..], &metadata, &file].concat())
}

fn check(entry: &Entry) -> Result<(), LibraryError> {
    let version = entry.preprocessing.len();
    if is_sha256(&entry.source_sha256) && version > 0 && version <= MAX_PREPROCESSING_BYTES {
        Ok(())
    } else {
        Err(LibraryError::Metadata)
    }
}

fn is_sha256(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// SHA-256 in lowercase hex.
fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut hex, byte| {
            // Writing to a string cannot fail.
            let _ = write!(hex, "{byte:02x}");
            hex
        })
}

#[cfg(test)]
mod tests;
