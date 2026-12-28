//! The `FSCODEC1` token file: the codebook ids of `EnCodec` 48 kHz stereo at
//! 6 kbps and 150 codec frames per second, segment by segment, and their chunks
//! for training. The frame rate is fixed by the supported codec architecture.
//!
//! A file is the magic `FSCODEC1`, the header length (`u32`, little-endian), a
//! JSON header and the ids of each segment, codebook by codebook, as
//! little-endian `u16`. Nothing follows. There is one version.
//!
//! A recording of any length is one file: nothing is refused for its size, and
//! memory grows only with the bytes actually read.

use std::fmt;
use std::io::{self, Read, Write};

mod chunk;
mod header;

pub use chunk::{Chunk, FRAMES_PER_CHUNK, SpecialTokens, chunks, chunks_with_size};

use header::{Header, HeaderSegment};

/// Ids in one frame, one per codebook.
pub const CODEBOOKS: usize = 4;
/// Every id is below this.
pub const CODEBOOK_SIZE: u16 = 1024;
/// `EnCodec` 48 kHz stereo sample rate, fixed by the codec architecture.
pub const SAMPLE_RATE: u32 = 48_000;
/// `EnCodec` codec frames per second, fixed by the codec architecture and token format.
pub const FRAME_RATE: u32 = 150;
/// Channels in the supported `EnCodec` architecture.
pub const CHANNELS: u16 = 2;

const MAGIC: &[u8; 8] = b"FSCODEC1";
/// Bytes of one frame in the file.
const FRAME_BYTES: usize = CODEBOOKS * 2;

/// The ids of one time step.
pub type Frame = [u16; CODEBOOKS];

/// One encoded segment.
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    /// What the segment's audio was divided by before encoding.
    pub scale: f64,
    /// Its ids.
    pub frames: Vec<Frame>,
}

/// The contents of a token file.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenFile {
    /// Samples per channel of the audio that was encoded.
    pub sample_count: u64,
    /// The segments in order.
    pub segments: Vec<Segment>,
}

/// What can go wrong.
#[derive(Debug)]
pub enum TokenError {
    /// Reading or writing failed, or the file ends early.
    Io(io::Error),
    /// Not a token file.
    Magic,
    /// A header length of zero, or a header longer than the format can say.
    HeaderLength,
    /// The header is not the expected JSON.
    Header(serde_json::Error),
    /// The header describes another codec or layout.
    Contract,
    /// No segments, an empty one, a scale that is not positive and finite, no
    /// samples, or counts that do not add up.
    Segments,
    /// More frames than fit in memory.
    TooLarge,
    /// An id outside the codebook.
    Code,
    /// Bytes after the last segment.
    Trailing,
    /// Special tokens that are equal to each other or to a codebook id.
    Tokens,
}

impl fmt::Display for TokenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "token file: {error}"),
            Self::Magic => write!(f, "not a token file"),
            Self::HeaderLength => write!(f, "invalid token file header length"),
            Self::Header(error) => write!(f, "invalid token file header: {error}"),
            Self::Contract => write!(f, "the token file is for another codec or layout"),
            Self::Segments => write!(f, "invalid segments in the token file"),
            Self::TooLarge => write!(f, "the token file has too many frames"),
            Self::Code => write!(f, "a codebook id is out of range"),
            Self::Trailing => write!(f, "bytes after the end of the token file"),
            Self::Tokens => write!(f, "special tokens overlap each other or the codebook"),
        }
    }
}

impl std::error::Error for TokenError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Header(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for TokenError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

fn valid_scale(scale: f64) -> bool {
    scale.is_finite() && scale > 0.0
}

impl TokenFile {
    /// Check the segments and return the number of frames.
    fn frame_count(&self) -> Result<usize, TokenError> {
        if self.sample_count == 0 || self.segments.is_empty() {
            return Err(TokenError::Segments);
        }
        let mut total = 0_usize;
        for segment in &self.segments {
            if segment.frames.is_empty() || !valid_scale(segment.scale) {
                return Err(TokenError::Segments);
            }
            total = total
                .checked_add(segment.frames.len())
                .ok_or(TokenError::TooLarge)?;
            if segment.frames.iter().flatten().any(|&c| c >= CODEBOOK_SIZE) {
                return Err(TokenError::Code);
            }
        }
        Ok(total)
    }

    /// Write the file.
    ///
    /// # Errors
    ///
    /// [`TokenError::Segments`], [`TokenError::TooLarge`], [`TokenError::Code`],
    /// [`TokenError::HeaderLength`] or [`TokenError::Io`]. Nothing is written
    /// unless the contents are valid.
    pub fn write<W: Write>(&self, mut out: W) -> Result<(), TokenError> {
        let total = self.frame_count()?;
        let segments = self
            .segments
            .iter()
            .map(|s| HeaderSegment {
                frame_count: s.frames.len() as u64,
                scale: s.scale,
            })
            .collect();
        let header = Header::new(self.sample_count, segments, total as u64);
        let header = serde_json::to_vec(&header).map_err(TokenError::Header)?;
        let length = u32::try_from(header.len()).map_err(|_| TokenError::HeaderLength)?;
        out.write_all(MAGIC)?;
        out.write_all(&length.to_le_bytes())?;
        out.write_all(&header)?;
        for segment in &self.segments {
            let bytes: Vec<u8> = (0..CODEBOOKS)
                .flat_map(|book| {
                    segment
                        .frames
                        .iter()
                        .flat_map(move |f| f[book].to_le_bytes())
                })
                .collect();
            out.write_all(&bytes)?;
        }
        out.flush()?;
        Ok(())
    }

    /// Read a whole file. Memory grows with the bytes actually read, never
    /// with a count the file merely claims.
    ///
    /// # Errors
    ///
    /// Any [`TokenError`] but [`TokenError::Tokens`].
    pub fn read<R: Read>(mut input: R) -> Result<Self, TokenError> {
        let mut magic = [0_u8; 8];
        input.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(TokenError::Magic);
        }
        let mut length = [0_u8; 4];
        input.read_exact(&mut length)?;
        let length = usize::try_from(u32::from_le_bytes(length))
            .ok()
            .filter(|&l| l > 0)
            .ok_or(TokenError::HeaderLength)?;
        let header: Header =
            serde_json::from_slice(&read_bytes(&mut input, length)?).map_err(TokenError::Header)?;
        let counts = header.check()?;
        let mut segments = Vec::new();
        for (count, scale) in counts {
            let bytes = count.checked_mul(FRAME_BYTES).ok_or(TokenError::TooLarge)?;
            let payload = read_bytes(&mut input, bytes)?;
            let mut frames = vec![[0_u16; CODEBOOKS]; count];
            for (book, column) in payload.chunks_exact(count * 2).enumerate() {
                for (frame, pair) in frames.iter_mut().zip(column.chunks_exact(2)) {
                    let code = u16::from_le_bytes([pair[0], pair[1]]);
                    if code >= CODEBOOK_SIZE {
                        return Err(TokenError::Code);
                    }
                    frame[book] = code;
                }
            }
            segments.push(Segment { scale, frames });
        }
        if input.take(1).read_to_end(&mut Vec::new())? != 0 {
            return Err(TokenError::Trailing);
        }
        Ok(Self {
            sample_count: header.original_sample_count,
            segments,
        })
    }
}

/// Exactly `count` bytes.
fn read_bytes(input: &mut impl Read, count: usize) -> Result<Vec<u8>, TokenError> {
    let mut bytes = Vec::new();
    input.take(count as u64).read_to_end(&mut bytes)?;
    if bytes.len() == count {
        Ok(bytes)
    } else {
        Err(io::Error::from(io::ErrorKind::UnexpectedEof).into())
    }
}

#[cfg(test)]
mod tests;
