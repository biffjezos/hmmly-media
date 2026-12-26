//! Preparing pictures for networks: [`resize`] turns RGBA frames into input
//! planes, [`bars`] finds the black bars around a clip's picture. The feature
//! `decode` adds reading JPEG, PNG and WebP files.
//!
//! Buffers that do not fit their stated size, zero sizes and sizes too large to
//! hold are errors. Nothing here reads files or starts threads.

use std::fmt;

pub mod bars;
mod convert;
#[cfg(feature = "decode")]
pub mod decode;
pub mod resize;

/// Why a picture was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageError {
    /// A width or height of zero.
    ZeroSize,
    /// A size whose buffers cannot be addressed or allocated.
    TooLarge,
    /// A buffer that does not fit the stated size.
    Length {
        /// Values the size asks for.
        expected: usize,
        /// Values given.
        found: usize,
    },
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroSize => write!(f, "a picture side is zero"),
            Self::TooLarge => write!(f, "the picture is too large"),
            Self::Length { expected, found } => {
                write!(f, "the buffer has {found} values, {expected} are needed")
            }
        }
    }
}

impl std::error::Error for ImageError {}

/// `width * height * channels`, for sides that are not zero.
fn size(width: usize, height: usize, channels: usize) -> Result<usize, ImageError> {
    if width == 0 || height == 0 {
        return Err(ImageError::ZeroSize);
    }
    width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(channels))
        .ok_or(ImageError::TooLarge)
}

/// That `buffer` holds exactly the values of the size.
fn fits<T>(buffer: &[T], width: usize, height: usize, channels: usize) -> Result<(), ImageError> {
    let expected = size(width, height, channels)?;
    if buffer.len() == expected {
        Ok(())
    } else {
        Err(ImageError::Length {
            expected,
            found: buffer.len(),
        })
    }
}

/// `len` default values, or an error if they cannot be allocated.
fn zeroed<T: Clone + Default>(len: usize) -> Result<Vec<T>, ImageError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| ImageError::TooLarge)?;
    values.resize(len, T::default());
    Ok(values)
}
