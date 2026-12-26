//! The byte formats a page and its compute server speak, the same code on both
//! sides so that the two cannot drift.
//!
//! * [`picture`] (`FSDP`): a network's input picture, page to server.
//! * [`reply`] (`FSDR`): depth and classes, server to page.
//! * [`pair`] (`FSDT`): a training pair, page to server.
//!
//! Every decoder treats its input as hostile: sizes are checked before anything
//! is allocated, inflating stops at the size the header allows, and what does
//! not fit is a [`CodecError`]. All numbers are little endian.

use std::fmt;

pub mod pair;
pub mod picture;
mod planes;
pub mod reply;

/// Why bytes were refused, or values could not be encoded. The text says what
/// is wrong and can be shown to whoever sent them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodecError(String);

impl CodecError {
    fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CodecError {}

/// Deflate level of every format.
const LEVEL: u8 = 3;

/// The `u16` at `at`, as a size.
fn size_at(bytes: &[u8], at: usize) -> usize {
    usize::from(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
}

/// The four bytes at `at`.
fn four(bytes: &[u8], at: usize) -> [u8; 4] {
    [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]
}

/// A size that was checked to fit `u16`, as its two bytes.
fn short(n: usize) -> Result<[u8; 2], CodecError> {
    u16::try_from(n)
        .map(u16::to_le_bytes)
        .map_err(|_| CodecError::new("a side is too long for the format"))
}

/// The length of a compressed body as its four bytes.
fn length(n: usize) -> Result<[u8; 4], CodecError> {
    u32::try_from(n)
        .map(u32::to_le_bytes)
        .map_err(|_| CodecError::new("the data is too long for the format"))
}
