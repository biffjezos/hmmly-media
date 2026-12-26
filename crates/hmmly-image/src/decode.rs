//! Reading one picture from the bytes of a JPEG, PNG or WebP (lossy or
//! lossless) file into RGBA.
//!
//! The format is found by the first bytes only, never by a name. A picture with
//! a side above [`MAX_SIDE`] or more than [`MAX_PIXELS`] pixels is refused from
//! its header, before any pixel is allocated.

use std::fmt;
use std::io::Cursor;

use image::{ImageDecoder, ImageFormat, ImageReader, Limits};
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::options::DecoderOptions;

/// Longest side a picture may have.
pub const MAX_SIDE: u32 = 8192;
/// Most pixels a picture may have.
pub const MAX_PIXELS: u64 = 64 * 1024 * 1024;

/// Bytes the PNG and WebP decoders may allocate.
const MAX_ALLOC: u64 = MAX_PIXELS * 4;

/// A format this module reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// JPEG.
    Jpeg,
    /// PNG.
    Png,
    /// WebP, lossy or lossless.
    Webp,
}

impl Format {
    fn of(bytes: &[u8]) -> Option<Self> {
        if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
            Some(Self::Jpeg)
        } else if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
            Some(Self::Png)
        } else if bytes.len() > 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
            Some(Self::Webp)
        } else {
            None
        }
    }
}

impl fmt::Display for Format {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Jpeg => "JPEG",
            Self::Png => "PNG",
            Self::Webp => "WebP",
        })
    }
}

/// Why a file was refused. [`DecodeError::Unsupported`] is a format this module
/// does not read; the other two are a bad file of a format it does read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    /// The first bytes are not those of a JPEG, PNG or WebP file.
    Unsupported {
        /// Up to four of them.
        head: Vec<u8>,
        /// Length of the file.
        len: usize,
    },
    /// The file is broken, cut off or uses something the decoder cannot read.
    Invalid {
        /// The format its first bytes name.
        format: Format,
        /// What the decoder said.
        reason: String,
    },
    /// A side above [`MAX_SIDE`], more than [`MAX_PIXELS`] pixels, or more
    /// memory than the decoder may take.
    TooLarge {
        /// The format its first bytes name.
        format: Format,
    },
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported { head, len } => {
                write!(f, "JPEG, PNG and WebP are accepted; the file starts with")?;
                if head.is_empty() {
                    write!(f, " nothing")?;
                }
                for byte in head {
                    write!(f, " {byte:02x}")?;
                }
                write!(f, " ({len} bytes)")
            }
            Self::Invalid { format, reason } => {
                write!(f, "not a valid {format} picture: {reason}")
            }
            Self::TooLarge { format } => write!(
                f,
                "the {format} picture is too large: at most {MAX_SIDE} pixels a side"
            ),
        }
    }
}

impl std::error::Error for DecodeError {}

/// A decoded picture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Picture {
    /// Pixels in a row.
    pub width: usize,
    /// Rows.
    pub height: usize,
    /// `width * height * 4` bytes, row by row.
    pub rgba: Vec<u8>,
}

fn invalid(format: Format, reason: impl fmt::Display) -> DecodeError {
    DecodeError::Invalid {
        format,
        reason: reason.to_string(),
    }
}

fn check_size(format: Format, width: u64, height: u64) -> Result<(), DecodeError> {
    let side = u64::from(MAX_SIDE);
    if width > side || height > side || width.saturating_mul(height) > MAX_PIXELS {
        Err(DecodeError::TooLarge { format })
    } else {
        Ok(())
    }
}

/// Decode the picture in `bytes`.
///
/// # Errors
///
/// See [`DecodeError`].
pub fn decode_picture(bytes: &[u8]) -> Result<Picture, DecodeError> {
    match Format::of(bytes) {
        Some(Format::Jpeg) => jpeg(bytes),
        Some(Format::Png) => other(bytes, Format::Png, ImageFormat::Png),
        Some(Format::Webp) => other(bytes, Format::Webp, ImageFormat::WebP),
        None => Err(DecodeError::Unsupported {
            head: bytes.iter().take(4).copied().collect(),
            len: bytes.len(),
        }),
    }
}

fn other(bytes: &[u8], format: Format, name: ImageFormat) -> Result<Picture, DecodeError> {
    let fault = |error: image::ImageError| match error {
        image::ImageError::Limits(_) => DecodeError::TooLarge { format },
        error => invalid(format, error),
    };
    let reader = || ImageReader::with_format(Cursor::new(bytes), name);
    // The header only.
    let (width, height) = reader().into_decoder().map_err(fault)?.dimensions();
    check_size(format, width.into(), height.into())?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_SIDE);
    limits.max_image_height = Some(MAX_SIDE);
    limits.max_alloc = Some(MAX_ALLOC);
    let mut reader = reader();
    reader.limits(limits);
    let rgba = reader.decode().map_err(fault)?.into_rgba8();
    let (width, height) = rgba.dimensions();
    Ok(Picture {
        width: usize::try_from(width).map_err(|_| DecodeError::TooLarge { format })?,
        height: usize::try_from(height).map_err(|_| DecodeError::TooLarge { format })?,
        rgba: rgba.into_raw(),
    })
}

fn jpeg(bytes: &[u8]) -> Result<Picture, DecodeError> {
    let format = Format::Jpeg;
    // The limits here are the format's own, so that the check below is the one
    // that answers.
    let options = DecoderOptions::default()
        .set_max_width(usize::from(u16::MAX))
        .set_max_height(usize::from(u16::MAX));
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    let fault = |error| invalid(format, format_args!("{error:?}"));
    decoder.decode_headers().map_err(fault)?;
    let (width, height) = decoder
        .dimensions()
        .ok_or_else(|| invalid(format, "it has no size"))?;
    check_size(
        format,
        u64::try_from(width).unwrap_or(u64::MAX),
        u64::try_from(height).unwrap_or(u64::MAX),
    )?;
    let rgb = decoder.decode().map_err(fault)?;
    if rgb.len() != width * height * 3 {
        return Err(invalid(
            format,
            format_args!(
                "{} bytes for {width} x {height} pixels, RGB expected",
                rgb.len()
            ),
        ));
    }
    let mut rgba = Vec::with_capacity(width * height * 4);
    for p in rgb.as_chunks::<3>().0 {
        rgba.extend_from_slice(&[p[0], p[1], p[2], 255]);
    }
    Ok(Picture {
        width,
        height,
        rgba,
    })
}
