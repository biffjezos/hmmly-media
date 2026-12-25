//! The `FMSKPCM1` upload format: a 32-byte header and interleaved `f32`
//! samples, mono or stereo.
//!
//! Header, little-endian: the magic `FMSKPCM1`, sample rate (`u32`), channel
//! count (`u16`), encoding (`u16`, always 1), frames (`u64`) and payload bytes
//! (`u64`).

use std::fmt;
use std::io::{self, Read};

use crate::mix::mean;
use crate::{MAX_CHANNELS, MAX_DURATION_SECONDS, MAX_SAMPLE_RATE, MIN_SAMPLE_RATE};

/// How a file in this format starts.
pub const MAGIC: &[u8; 8] = b"FMSKPCM1";
/// Bytes before the samples.
pub const HEADER_BYTES: usize = 32;
/// Most bytes of samples in one file.
pub const MAX_PAYLOAD_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Most input channels [`encode`] mixes down.
pub const MAX_SOURCE_CHANNELS: usize = 32;

const FLOAT32: u16 = 1;
/// Samples returned by one [`Reader::next_chunk`], at most.
const CHUNK_SAMPLES: usize = 16 * 1024;

/// What can go wrong.
#[derive(Debug)]
pub enum PcmError {
    /// Reading failed.
    Io(io::Error),
    /// Not this format, or an encoding other than `f32`.
    Unsupported,
    /// The content is shorter or longer than its header says, or the header
    /// contradicts itself.
    Malformed,
    /// A sample rate outside the crate's limits.
    SampleRate(u32),
    /// A channel count of zero or too high.
    Channels(usize),
    /// A sample that is infinite or not a number.
    NonFinite,
    /// Longer than [`MAX_DURATION_SECONDS`] or [`MAX_PAYLOAD_BYTES`].
    TooLong,
}

impl fmt::Display for PcmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "cannot read the audio: {error}"),
            Self::Unsupported => write!(f, "not a supported PCM upload"),
            Self::Malformed => write!(f, "the audio is damaged or incomplete"),
            Self::SampleRate(rate) => write!(f, "sample rate {rate} Hz is not supported"),
            Self::Channels(count) => write!(f, "{count} channels are not supported"),
            Self::NonFinite => write!(f, "a sample is infinite or not a number"),
            Self::TooLong => write!(f, "the audio is too long"),
        }
    }
}

impl std::error::Error for PcmError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

/// A premature end is damage, not an I/O failure.
fn damaged(error: io::Error) -> PcmError {
    if error.kind() == io::ErrorKind::UnexpectedEof {
        PcmError::Malformed
    } else {
        PcmError::Io(error)
    }
}

/// The payload bytes of audio within the limits.
fn payload_bytes(rate: u32, channels: usize, frames: u64) -> Result<u64, PcmError> {
    if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&rate) {
        return Err(PcmError::SampleRate(rate));
    }
    if !(1..=MAX_CHANNELS).contains(&channels) {
        return Err(PcmError::Channels(channels));
    }
    if frames == 0 {
        return Err(PcmError::Malformed);
    }
    if frames > u64::from(rate) * u64::from(MAX_DURATION_SECONDS) {
        return Err(PcmError::TooLong);
    }
    // At most 192 000 * 3600 * 2 * 4.
    let bytes = frames * channels as u64 * 4;
    if bytes > MAX_PAYLOAD_BYTES {
        return Err(PcmError::TooLong);
    }
    Ok(bytes)
}

/// The file for decoded audio, one slice per channel. More than two channels
/// become stereo: the even ones averaged left, the odd ones right. Samples are
/// clamped to -1 to 1.
///
/// # Errors
///
/// [`PcmError::Channels`] for none or more than [`MAX_SOURCE_CHANNELS`],
/// [`PcmError::Malformed`] for no samples or channels of unequal length,
/// [`PcmError::SampleRate`], [`PcmError::TooLong`] or [`PcmError::NonFinite`].
pub fn encode(sample_rate: u32, source: &[&[f32]]) -> Result<Vec<u8>, PcmError> {
    if !(1..=MAX_SOURCE_CHANNELS).contains(&source.len()) {
        return Err(PcmError::Channels(source.len()));
    }
    let frames = source[0].len();
    if source.iter().any(|c| c.len() != frames) {
        return Err(PcmError::Malformed);
    }
    let channels = source.len().min(MAX_CHANNELS);
    let payload = payload_bytes(sample_rate, channels, frames as u64)?;
    if !source.iter().copied().flatten().all(|s| s.is_finite()) {
        return Err(PcmError::NonFinite);
    }
    let size = usize::try_from(payload).map_err(|_| PcmError::TooLong)?;
    let mut out = Vec::with_capacity(HEADER_BYTES + size);
    out.extend_from_slice(MAGIC);
    out.extend(sample_rate.to_le_bytes());
    out.extend(u16::try_from(channels).unwrap_or(u16::MAX).to_le_bytes());
    out.extend(FLOAT32.to_le_bytes());
    out.extend((frames as u64).to_le_bytes());
    out.extend(payload.to_le_bytes());
    for index in 0..frames {
        for channel in 0..channels {
            let group = source.iter().skip(channel).step_by(channels);
            let count = (source.len() - channel).div_ceil(channels);
            let sample = mean(Group(group, count), index);
            out.extend(sample.clamp(-1.0, 1.0).to_le_bytes());
        }
    }
    Ok(out)
}

/// An iterator that knows its length.
struct Group<I>(I, usize);

impl<I: Iterator> Iterator for Group<I> {
    type Item = I::Item;

    fn next(&mut self) -> Option<I::Item> {
        let item = self.0.next()?;
        self.1 -= 1;
        Some(item)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.1, Some(self.1))
    }
}

impl<I: Iterator> ExactSizeIterator for Group<I> {}

/// An upload being read, chunk by chunk.
#[derive(Debug)]
pub struct Reader<R> {
    input: R,
    rate: u32,
    channels: usize,
    frames: u64,
    remaining: u64,
    failed: bool,
}

impl<R: Read> Reader<R> {
    /// Read and check the header.
    ///
    /// # Errors
    ///
    /// Any [`PcmError`] but [`PcmError::NonFinite`].
    pub fn new(mut input: R) -> Result<Self, PcmError> {
        let mut magic = [0_u8; 8];
        input.read_exact(&mut magic).map_err(damaged)?;
        if &magic != MAGIC {
            return Err(PcmError::Unsupported);
        }
        let rate = u32::from_le_bytes(field(&mut input)?);
        let channels = usize::from(u16::from_le_bytes(field(&mut input)?));
        let encoding = u16::from_le_bytes(field(&mut input)?);
        let frames = u64::from_le_bytes(field(&mut input)?);
        let declared = u64::from_le_bytes(field(&mut input)?);
        if encoding != FLOAT32 {
            return Err(PcmError::Unsupported);
        }
        if declared != payload_bytes(rate, channels, frames)? {
            return Err(PcmError::Malformed);
        }
        Ok(Self {
            input,
            rate,
            channels,
            frames,
            remaining: declared,
            failed: false,
        })
    }

    /// Sample rate in Hz.
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.rate
    }

    /// Number of channels, one or two.
    #[must_use]
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Frames in the file.
    #[must_use]
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// The next interleaved samples, or `None` at the end. After an error every
    /// further call fails. The end is only reported once the input has ended
    /// where the header said.
    ///
    /// # Errors
    ///
    /// [`PcmError::Io`], [`PcmError::Malformed`] or [`PcmError::NonFinite`].
    pub fn next_chunk(&mut self) -> Result<Option<Vec<f32>>, PcmError> {
        if self.failed {
            return Err(PcmError::Malformed);
        }
        let result = self.read();
        self.failed = result.is_err();
        result
    }

    fn read(&mut self) -> Result<Option<Vec<f32>>, PcmError> {
        if self.remaining == 0 {
            let mut extra = Vec::new();
            (&mut self.input)
                .take(1)
                .read_to_end(&mut extra)
                .map_err(PcmError::Io)?;
            return if extra.is_empty() {
                Ok(None)
            } else {
                Err(PcmError::Malformed)
            };
        }
        let size = usize::try_from(self.remaining)
            .unwrap_or(usize::MAX)
            .min(CHUNK_SAMPLES * 4);
        let mut bytes = vec![0_u8; size];
        self.input.read_exact(&mut bytes).map_err(damaged)?;
        let samples: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        if !samples.iter().all(|s| s.is_finite()) {
            return Err(PcmError::NonFinite);
        }
        self.remaining -= size as u64;
        Ok(Some(samples))
    }
}

fn field<const N: usize>(input: &mut impl Read) -> Result<[u8; N], PcmError> {
    let mut bytes = [0_u8; N];
    input.read_exact(&mut bytes).map_err(damaged)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(bytes: &[u8]) -> Result<Vec<f32>, PcmError> {
        let mut reader = Reader::new(bytes)?;
        let mut samples = Vec::new();
        while let Some(chunk) = reader.next_chunk()? {
            samples.extend(chunk);
        }
        Ok(samples)
    }

    fn stereo() -> Vec<u8> {
        encode(8_000, &[&[0.25, 0.75], &[-0.5, -1.5]]).unwrap()
    }

    #[test]
    fn writes_the_layout_and_reads_it_back() {
        let bytes = stereo();
        let mut expected = b"FMSKPCM1".to_vec();
        expected.extend(8_000_u32.to_le_bytes());
        expected.extend(2_u16.to_le_bytes());
        expected.extend(1_u16.to_le_bytes());
        expected.extend(2_u64.to_le_bytes());
        expected.extend(16_u64.to_le_bytes());
        // The last sample is clamped.
        for sample in [0.25_f32, -0.5, 0.75, -1.0] {
            expected.extend(sample.to_le_bytes());
        }
        assert_eq!(bytes, expected);
        let reader = Reader::new(&bytes[..]).unwrap();
        assert_eq!(
            (reader.sample_rate(), reader.channels(), reader.frames()),
            (8_000, 2, 2)
        );
        assert_eq!(all(&bytes).unwrap(), [0.25, -0.5, 0.75, -1.0]);
    }

    #[test]
    fn more_channels_become_stereo() {
        let bytes = encode(8_000, &[&[0.5], &[0.25], &[-0.25], &[0.75], &[0.5]]).unwrap();
        let samples = all(&bytes).unwrap();
        assert!((samples[0] - 0.25).abs() < 1e-6, "{samples:?}");
        assert!((samples[1] - 0.5).abs() < 1e-6, "{samples:?}");
        assert_eq!(all(&encode(8_000, &[&[0.5]]).unwrap()).unwrap(), [0.5]);
    }

    #[test]
    fn a_long_file_comes_in_chunks() {
        let samples = vec![0.5; 40_000];
        let bytes = encode(48_000, &[&samples]).unwrap();
        let mut reader = Reader::new(&bytes[..]).unwrap();
        assert_eq!(reader.next_chunk().unwrap().unwrap().len(), CHUNK_SAMPLES);
        assert_eq!(all(&bytes).unwrap(), samples);
    }

    #[test]
    fn damaged_uploads_are_refused() {
        let good = stereo();
        for length in 0..good.len() {
            assert!(all(&good[..length]).is_err(), "cut to {length}");
        }
        let mut long = good.clone();
        long.push(0);
        assert!(matches!(all(&long), Err(PcmError::Malformed)));
        let with = |at: usize, value: &[u8]| {
            let mut bytes = good.clone();
            bytes[at..at + value.len()].copy_from_slice(value);
            all(&bytes)
        };
        assert!(matches!(with(0, b"X"), Err(PcmError::Unsupported)));
        assert!(matches!(with(14, &[2, 0]), Err(PcmError::Unsupported)));
        assert!(matches!(with(8, &[1, 0]), Err(PcmError::SampleRate(_))));
        assert!(matches!(with(12, &[3, 0]), Err(PcmError::Channels(3))));
        assert!(matches!(with(16, &[0; 8]), Err(PcmError::Malformed)));
        assert!(matches!(with(16, &[0xff; 8]), Err(PcmError::TooLong)));
        assert!(matches!(with(24, &[8]), Err(PcmError::Malformed)));
        assert!(matches!(
            with(32, &f32::NAN.to_le_bytes()),
            Err(PcmError::NonFinite)
        ));
    }

    #[test]
    fn the_size_limit_holds() {
        assert!(matches!(
            payload_bytes(192_000, 2, 192_000 * 3_600),
            Err(PcmError::TooLong)
        ));
    }

    #[test]
    fn bad_audio_is_not_encoded() {
        assert!(matches!(encode(8_000, &[]), Err(PcmError::Channels(0))));
        assert!(matches!(encode(8_000, &[&[]]), Err(PcmError::Malformed)));
        assert!(matches!(
            encode(8_000, &[&[0.0], &[]]),
            Err(PcmError::Malformed)
        ));
        assert!(matches!(
            encode(7_999, &[&[0.0]]),
            Err(PcmError::SampleRate(7_999))
        ));
        assert!(matches!(
            encode(8_000, &[&[f32::INFINITY]]),
            Err(PcmError::NonFinite)
        ));
    }
}
