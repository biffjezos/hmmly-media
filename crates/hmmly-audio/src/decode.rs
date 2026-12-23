//! Reading WAV, FLAC, MP3 and Ogg Vorbis audio, packet by packet.
//!
//! Anything unexpected is an error: a damaged packet, a stream that changes its
//! layout, or fewer frames than the file declares.
//!
//! The underlying parsers can panic on some damaged input. Such a panic is
//! caught and reported as [`DecodeError::Malformed`]; the panic hook still runs,
//! and a build with `panic = "abort"` aborts instead.

use std::fmt;
use std::fs::File;
use std::io::{self, Cursor};
use std::panic::{self, AssertUnwindSafe};
use std::path::Path;

use symphonia::core::audio::Channels;
use symphonia::core::codecs::CodecParameters;
use symphonia::core::codecs::audio::{AudioDecoder, AudioDecoderOptions};
use symphonia::core::errors::Error;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, FormatReader, TrackType};
use symphonia::core::io::{MediaSource, MediaSourceStream, MediaSourceStreamOptions};
use symphonia::core::meta::MetadataOptions;

use crate::{MAX_CHANNELS, MAX_DURATION_SECONDS, MAX_SAMPLE_RATE, MIN_SAMPLE_RATE};

/// Why a file could not be read.
#[derive(Debug)]
pub enum DecodeError {
    /// The file could not be opened or read.
    Io(io::Error),
    /// Not a supported container or codec.
    Unsupported,
    /// The content is damaged, truncated or inconsistent.
    Malformed,
    /// A sample rate outside the crate's limits.
    SampleRate(u32),
    /// No channels, or more than [`MAX_CHANNELS`].
    Channels(usize),
    /// A sample that is infinite or not a number.
    NonFinite,
    /// Longer than [`MAX_DURATION_SECONDS`].
    TooLong,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "cannot read the audio: {error}"),
            Self::Unsupported => write!(f, "not a supported audio format"),
            Self::Malformed => write!(f, "the audio is damaged or incomplete"),
            Self::SampleRate(rate) => write!(f, "sample rate {rate} Hz is not supported"),
            Self::Channels(count) => write!(f, "{count} channels are not supported"),
            Self::NonFinite => write!(f, "a sample is infinite or not a number"),
            Self::TooLong => write!(f, "audio is longer than {MAX_DURATION_SECONDS} seconds"),
        }
    }
}

impl std::error::Error for DecodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

/// Errors while reading an opened stream. A premature end is damage, not I/O.
fn damaged(error: Error) -> DecodeError {
    match error {
        Error::IoError(e) if e.kind() != io::ErrorKind::UnexpectedEof => DecodeError::Io(e),
        Error::Unsupported(_) => DecodeError::Unsupported,
        _ => DecodeError::Malformed,
    }
}

/// Run parser code, turning a panic into an error. The caller must not use the
/// parser state again after an error.
fn contained<T>(run: impl FnOnce() -> Result<T, DecodeError>) -> Result<T, DecodeError> {
    panic::catch_unwind(AssertUnwindSafe(run)).unwrap_or(Err(DecodeError::Malformed))
}

/// An open audio stream. Read it with [`Decoder::next_chunk`].
pub struct Decoder {
    format: Box<dyn FormatReader>,
    codec: Box<dyn AudioDecoder>,
    track: u32,
    rate: u32,
    channels: usize,
    declared: Option<u64>,
    frames: u64,
    max_frames: u64,
    failed: bool,
}

impl fmt::Debug for Decoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Decoder")
            .field("rate", &self.rate)
            .field("channels", &self.channels)
            .field("frames", &self.frames)
            .finish_non_exhaustive()
    }
}

impl Decoder {
    /// Open a file. The extension is only a hint.
    ///
    /// # Errors
    ///
    /// See [`DecodeError`].
    pub fn open(path: impl AsRef<Path>) -> Result<Self, DecodeError> {
        let path = path.as_ref();
        let file = File::open(path).map_err(DecodeError::Io)?;
        let mut hint = Hint::new();
        if let Some(extension) = path.extension().and_then(|e| e.to_str()) {
            hint.with_extension(extension);
        }
        contained(|| Self::new(Box::new(file), &hint))
    }

    /// Read audio held in memory.
    ///
    /// # Errors
    ///
    /// See [`DecodeError`].
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, DecodeError> {
        contained(|| Self::new(Box::new(Cursor::new(bytes)), &Hint::new()))
    }

    fn new(source: Box<dyn MediaSource>, hint: &Hint) -> Result<Self, DecodeError> {
        let stream = MediaSourceStream::new(source, MediaSourceStreamOptions::default());
        let format = symphonia::default::get_probe()
            .probe(
                hint,
                stream,
                FormatOptions::default(),
                MetadataOptions::default(),
            )
            .map_err(|e| match e {
                Error::IoError(e) if e.kind() != io::ErrorKind::UnexpectedEof => DecodeError::Io(e),
                _ => DecodeError::Unsupported,
            })?;
        let track = format
            .default_track(TrackType::Audio)
            .ok_or(DecodeError::Unsupported)?;
        let Some(CodecParameters::Audio(params)) = &track.codec_params else {
            return Err(DecodeError::Unsupported);
        };
        let rate = params.sample_rate.ok_or(DecodeError::Malformed)?;
        if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&rate) {
            return Err(DecodeError::SampleRate(rate));
        }
        if let Some(channels) = &params.channels {
            check_channels(channels.count())?;
        }
        let codec = symphonia::default::get_codecs()
            .make_audio_decoder(params, &AudioDecoderOptions::default())
            .map_err(|_| DecodeError::Unsupported)?;
        let max_frames = u64::from(rate) * u64::from(MAX_DURATION_SECONDS);
        let declared = track.num_frames;
        if declared.is_some_and(|n| n > max_frames) {
            return Err(DecodeError::TooLong);
        }
        let mut decoder = Self {
            channels: params.channels.as_ref().map_or(0, Channels::count),
            track: track.id,
            format,
            codec,
            rate,
            declared,
            frames: 0,
            max_frames,
            failed: false,
        };
        if decoder.channels == 0 {
            return Err(DecodeError::Unsupported);
        }
        decoder.channels = check_channels(decoder.channels)?;
        Ok(decoder)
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

    /// The next interleaved samples, or `None` at the end. After an error every
    /// further call fails.
    ///
    /// # Errors
    ///
    /// See [`DecodeError`].
    pub fn next_chunk(&mut self) -> Result<Option<Vec<f32>>, DecodeError> {
        if self.failed {
            return Err(DecodeError::Malformed);
        }
        let result = contained(|| self.read());
        self.failed = result.is_err();
        result
    }

    fn read(&mut self) -> Result<Option<Vec<f32>>, DecodeError> {
        loop {
            let Some(packet) = self.format.next_packet().map_err(damaged)? else {
                if self.frames == 0 || self.declared.is_some_and(|n| self.frames < n) {
                    return Err(DecodeError::Malformed);
                }
                return Ok(None);
            };
            if packet.track_id != self.track {
                continue;
            }
            let buffer = self.codec.decode(&packet).map_err(damaged)?;
            if buffer.spec().rate() != self.rate
                || buffer.spec().channels().count() != self.channels
            {
                return Err(DecodeError::Malformed);
            }
            let frames = u64::try_from(buffer.frames()).map_err(|_| DecodeError::TooLong)?;
            if frames > self.max_frames - self.frames {
                return Err(DecodeError::TooLong);
            }
            if frames == 0 {
                continue;
            }
            let mut samples = Vec::new();
            buffer.copy_to_vec_interleaved(&mut samples);
            if !samples.iter().all(|s: &f32| s.is_finite()) {
                return Err(DecodeError::NonFinite);
            }
            self.frames += frames;
            return Ok(Some(samples));
        }
    }
}

fn check_channels(count: usize) -> Result<usize, DecodeError> {
    if (1..=MAX_CHANNELS).contains(&count) {
        Ok(count)
    } else {
        Err(DecodeError::Channels(count))
    }
}
