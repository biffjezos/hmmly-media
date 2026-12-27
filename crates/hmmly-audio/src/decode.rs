//! Reading WAV, FLAC, MP3, Ogg Vorbis and AAC audio, packet by packet. AAC
//! comes on its own or in MP4 files (`.m4a`, `.mp4`), whose other tracks are
//! passed over.
//!
//! AAC is read in its low-complexity profile only; HE-AAC that says so is
//! refused. HE-AAC need not say so: it can then not be told apart from AAC at
//! 24 kHz or below and is read without its high band. [`Decoder::may_be_he_aac`]
//! says when that may be so, for the caller to pass on. Opus and `WebM` or
//! Matroska files are refused by name. The samples an AAC
//! encoder adds before and after the audio are not removed, so there are a few
//! thousand frames more than the original had. A cut-off `.aac` stream has no
//! length to miss and reads as shorter audio.
//!
//! Anything unexpected is an error: a damaged packet, a stream that changes its
//! layout, or fewer frames than the file declares.
//!
//! [`AudioTrack`] copies the AAC track out of an MP4 file without decoding it.
//!
//! The underlying parsers can panic on some damaged input. Such a panic is
//! caught and reported as [`DecodeError::Malformed`]; the panic hook still runs,
//! and a build with `panic = "abort"` aborts instead.

use std::fmt;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::panic::{self, AssertUnwindSafe};
use std::path::Path;

use symphonia::core::audio::Channels;
use symphonia::core::codecs::CodecParameters;
use symphonia::core::codecs::audio::well_known::{CODEC_ID_AAC, CODEC_ID_OPUS};
use symphonia::core::codecs::audio::{AudioDecoder, AudioDecoderOptions};
use symphonia::core::errors::Error;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::well_known::FORMAT_ID_ADTS;
use symphonia::core::formats::{FormatOptions, FormatReader, TrackType};
use symphonia::core::io::{MediaSource, MediaSourceStream, MediaSourceStreamOptions};
use symphonia::core::meta::MetadataOptions;

use crate::{MAX_CHANNELS, MAX_SAMPLE_RATE, MIN_SAMPLE_RATE};

/// The highest rate at which AAC may be HE-AAC that does not say so.
const MAX_HIDDEN_HE_AAC_RATE: u32 = 24_000;
/// How a `WebM` or Matroska file starts.
const MATROSKA: [u8; 4] = [0x1a, 0x45, 0xdf, 0xa3];

/// Why a file could not be read.
#[derive(Debug)]
pub enum DecodeError {
    /// The file could not be opened or read.
    Io(io::Error),
    /// Not a supported container or codec.
    Unsupported,
    /// HE-AAC that says so, or another AAC that is not read.
    Aac,
    /// Opus audio.
    Opus,
    /// A `WebM` or Matroska file.
    Matroska,
    /// The content is damaged, truncated or inconsistent.
    Malformed,
    /// A sample rate outside the crate's limits.
    SampleRate(u32),
    /// No channels, or more than [`MAX_CHANNELS`].
    Channels(usize),
    /// A sample that is infinite or not a number.
    NonFinite,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "cannot read the audio: {error}"),
            Self::Unsupported => write!(f, "not a supported audio format"),
            Self::Aac => write!(
                f,
                "this AAC is not supported: HE-AAC is not read, only low-complexity \
                 AAC in mono or stereo"
            ),
            Self::Opus => write!(f, "Opus audio is not supported"),
            Self::Matroska => write!(f, "WebM and Matroska files are not supported"),
            Self::Malformed => write!(f, "the audio is damaged or incomplete"),
            Self::SampleRate(rate) => write!(f, "sample rate {rate} Hz is not supported"),
            Self::Channels(count) => write!(f, "{count} channels are not supported"),
            Self::NonFinite => write!(f, "a sample is infinite or not a number"),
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

/// The readers' own look at a source: its container and tracks.
fn probe(source: Box<dyn MediaSource>, hint: &Hint) -> Result<Box<dyn FormatReader>, DecodeError> {
    let stream = MediaSourceStream::new(source, MediaSourceStreamOptions::default());
    symphonia::default::get_probe()
        .probe(
            hint,
            stream,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| match e {
            Error::IoError(e) if e.kind() != io::ErrorKind::UnexpectedEof => DecodeError::Io(e),
            _ => DecodeError::Unsupported,
        })
}

/// Whether a file holds a video track.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoTrack {
    /// It has one.
    Yes,
    /// It is a readable file with audio or subtitle tracks only.
    No,
    /// It cannot be told. Treat such a file as one that may hold video.
    Unknown,
}

/// Whether the file in `source` holds a video track, told by its content and
/// not its name, without decoding anything. The track list of an MP4 file may
/// be at its end, so `source` must be the whole file.
///
/// [`VideoTrack::No`] is the answer only for a WAV, FLAC, MP3, AAC, Ogg or MP4
/// file that is read and whose every track is audio or subtitles. Anything
/// else (`WebM`, AVI, a track of an unknown kind, a damaged file, a read that
/// fails) is [`VideoTrack::Unknown`]. Data appended after the file's own end is
/// not looked at.
#[must_use]
pub fn video_track(source: impl Read + Seek + Send + Sync + 'static) -> VideoTrack {
    contained(|| {
        let mut source = Source::new(source).map_err(DecodeError::Io)?;
        let begin = source.stream_position().map_err(DecodeError::Io)?;
        let mut start = Vec::new();
        (&mut source)
            .take(12)
            .read_to_end(&mut start)
            .map_err(DecodeError::Io)?;
        source
            .seek(SeekFrom::Start(begin))
            .map_err(DecodeError::Io)?;
        // The readers search for their data, so they would also find audio
        // frames inside a container that they do not know.
        if !starts_like_a_read_format(&start) {
            return Ok(VideoTrack::Unknown);
        }
        let format = probe(Box::new(source), &Hint::new())?;
        let mut answer = VideoTrack::Unknown;
        for track in format.tracks() {
            match track.codec_params {
                Some(CodecParameters::Video(_)) => return Ok(VideoTrack::Yes),
                Some(CodecParameters::Audio(_) | CodecParameters::Subtitle(_)) => {
                    answer = VideoTrack::No;
                }
                _ => return Ok(VideoTrack::Unknown),
            }
        }
        Ok(answer)
    })
    .unwrap_or(VideoTrack::Unknown)
}

/// Whether a file's first bytes are those of a container or stream read here.
fn starts_like_a_read_format(start: &[u8]) -> bool {
    matches!(
        start,
        [b'R', b'I', b'F', b'F', _, _, _, _, b'W', b'A', b'V', b'E', ..]
            | [b'f', b'L', b'a', b'C', ..]
            | [b'O', b'g', b'g', b'S', ..]
            | [_, _, _, _, b'f', b't', b'y', b'p', ..]
            | [b'I', b'D', b'3', ..]
            // MPEG audio and ADTS frames.
            | [0xff, 0xe0..=0xff, ..]
    )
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
    may_be_he_aac: bool,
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

    /// Read audio from the caller's source, piece by piece: a file, bytes in a
    /// `Cursor`, or anything that reads and seeks. `extension` is only a hint.
    ///
    /// # Errors
    ///
    /// See [`DecodeError`].
    pub fn from_reader(
        source: impl Read + Seek + Send + Sync + 'static,
        extension: Option<&str>,
    ) -> Result<Self, DecodeError> {
        let mut hint = Hint::new();
        if let Some(extension) = extension {
            hint.with_extension(extension);
        }
        contained(|| {
            let source = Source::new(source).map_err(DecodeError::Io)?;
            Self::new(Box::new(source), &hint)
        })
    }

    fn new(mut source: Box<dyn MediaSource>, hint: &Hint) -> Result<Self, DecodeError> {
        // No reader for these is built in, so they are told by their start.
        let mut start = Vec::new();
        let begin = source.stream_position().map_err(DecodeError::Io)?;
        (&mut source)
            .take(MATROSKA.len() as u64)
            .read_to_end(&mut start)
            .map_err(DecodeError::Io)?;
        source
            .seek(SeekFrom::Start(begin))
            .map_err(DecodeError::Io)?;
        if start == MATROSKA {
            return Err(DecodeError::Matroska);
        }
        Self::from_format(probe(source, hint)?)
    }

    fn from_format(format: Box<dyn FormatReader>) -> Result<Self, DecodeError> {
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
        if params.codec == CODEC_ID_OPUS {
            return Err(DecodeError::Opus);
        }
        let aac = params.codec == CODEC_ID_AAC;
        let codec = symphonia::default::get_codecs()
            .make_audio_decoder(params, &AudioDecoderOptions::default())
            .map_err(|_| {
                if aac {
                    DecodeError::Aac
                } else {
                    DecodeError::Unsupported
                }
            })?;
        // The decoder's rate is that of the AAC stream itself.
        let may_be_he_aac = aac
            && codec
                .codec_params()
                .sample_rate
                .is_some_and(|r| r <= MAX_HIDDEN_HE_AAC_RATE);
        // A bare AAC stream declares no length: the reader only estimates one
        // from the bit rate.
        let declared = track
            .num_frames
            .filter(|_| format.format_info().format != FORMAT_ID_ADTS);
        let mut decoder = Self {
            channels: params.channels.as_ref().map_or(0, Channels::count),
            track: track.id,
            format,
            codec,
            rate,
            declared,
            frames: 0,
            may_be_he_aac,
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

    /// Whether this is AAC at 24 kHz or below, which may be HE-AAC that does
    /// not say so: the audio then lacks its high band and has half the sample
    /// rate it should. Plain AAC at such a rate is read as it is.
    #[must_use]
    pub fn may_be_he_aac(&self) -> bool {
        self.may_be_he_aac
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
            let frames = buffer.frames() as u64;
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

/// The sample rates an ADTS header can name, by their index in it.
const ADTS_RATES: [u32; 13] = [
    96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000,
    7_350,
];
/// Length of the header put before each copied AAC packet.
const ADTS_HEADER: usize = 7;
/// The longest frame, header included, that an ADTS header can describe.
const ADTS_LIMIT: usize = 0x1fff;
/// A piece of copied audio is returned once it is at least this long.
const COPY_PIECE: usize = 64 * 1024;

/// Why an audio track could not be copied.
#[derive(Debug)]
pub enum CopyError {
    /// Not an MP4 file (`.mp4`, `.m4v`, `.m4a`).
    NotMp4,
    /// No audio track that can be read.
    NoAudio,
    /// The audio track is not AAC.
    NotAac,
    /// The audio cannot be read, or is an AAC that is not supported.
    Audio(DecodeError),
}

impl fmt::Display for CopyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotMp4 => write!(f, "not an MP4 file"),
            Self::NoAudio => write!(f, "the file has no audio track that can be read"),
            Self::NotAac => write!(f, "the audio track is not AAC and cannot be copied"),
            Self::Audio(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for CopyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Audio(error) => error.source(),
            _ => None,
        }
    }
}

/// The AAC track of an MP4 file, copied packet by packet into an ADTS (`.aac`)
/// stream without decoding it. The stream holds that audio and nothing else: no
/// picture, other track or tag. [`Decoder`] reads the same samples from it as
/// from the MP4 file.
pub struct AudioTrack {
    source: Decoder,
    /// The first three header bytes and the channel bits of the fourth.
    header: [u8; 4],
}

impl fmt::Debug for AudioTrack {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AudioTrack")
            .field("source", &self.source)
            .finish_non_exhaustive()
    }
}

impl AudioTrack {
    /// Opens the MP4 file in `source`, read piece by piece. The track copied is
    /// the one [`Decoder`] would decode.
    ///
    /// # Errors
    ///
    /// See [`CopyError`].
    pub fn new(source: impl Read + Seek + Send + Sync + 'static) -> Result<Self, CopyError> {
        panic::catch_unwind(AssertUnwindSafe(|| Self::open(source)))
            .unwrap_or(Err(CopyError::Audio(DecodeError::Malformed)))
    }

    fn open(source: impl Read + Seek + Send + Sync + 'static) -> Result<Self, CopyError> {
        let io = |e| CopyError::Audio(DecodeError::Io(e));
        let mut source = Source::new(source).map_err(io)?;
        let begin = source.stream_position().map_err(io)?;
        let mut start = Vec::new();
        (&mut source).take(8).read_to_end(&mut start).map_err(io)?;
        source.seek(SeekFrom::Start(begin)).map_err(io)?;
        if start.get(4..) != Some(b"ftyp".as_slice()) {
            return Err(CopyError::NotMp4);
        }
        let format = probe(Box::new(source), &Hint::new()).map_err(CopyError::Audio)?;
        match format
            .default_track(TrackType::Audio)
            .map(|t| &t.codec_params)
        {
            Some(Some(CodecParameters::Audio(params))) if params.codec == CODEC_ID_AAC => {}
            Some(Some(CodecParameters::Audio(_))) => return Err(CopyError::NotAac),
            _ => return Err(CopyError::NoAudio),
        }
        // What the decoder takes is low-complexity AAC in one or two channels.
        let source = Decoder::from_format(format).map_err(CopyError::Audio)?;
        let rate = ADTS_RATES
            .iter()
            .position(|&r| r == source.rate)
            .and_then(|i| u8::try_from(i).ok())
            .ok_or(CopyError::Audio(DecodeError::SampleRate(source.rate)))?;
        let channels = u8::try_from(source.channels).unwrap_or_default();
        // Sync word, MPEG-4 without checksum, low complexity.
        let header = [0xff, 0xf1, 0x40 | (rate << 2), channels << 6];
        Ok(Self { source, header })
    }

    /// The next piece of the `.aac` stream, or `None` at the end. Append the
    /// pieces in order. After an error every further call fails.
    ///
    /// # Errors
    ///
    /// [`CopyError::Audio`] for a read that fails or a damaged or cut-off file.
    pub fn next_chunk(&mut self) -> Result<Option<Vec<u8>>, CopyError> {
        if self.source.failed {
            return Err(CopyError::Audio(DecodeError::Malformed));
        }
        let result = contained(|| self.copy());
        self.source.failed = result.is_err();
        result.map_err(CopyError::Audio)
    }

    fn copy(&mut self) -> Result<Option<Vec<u8>>, DecodeError> {
        let mut piece = Vec::new();
        while piece.len() < COPY_PIECE {
            let source = &mut self.source;
            let Some(packet) = source.format.next_packet().map_err(damaged)? else {
                if source.frames == 0 || source.declared.is_some_and(|n| source.frames < n) {
                    return Err(DecodeError::Malformed);
                }
                break;
            };
            if packet.track_id != source.track {
                continue;
            }
            let length = packet.data.len() + ADTS_HEADER;
            if packet.data.is_empty() || length > ADTS_LIMIT {
                return Err(DecodeError::Malformed);
            }
            let [sync, kind, profile, channels] = self.header;
            let bits = |value: usize| u8::try_from(value & 0xff).unwrap_or_default();
            piece.extend_from_slice(&[
                sync,
                kind,
                profile,
                channels | bits(length >> 11),
                bits(length >> 3),
                bits((length & 7) << 5) | 0x1f,
                0xfc,
            ]);
            piece.extend_from_slice(&packet.data);
            // A low-complexity packet is 1024 frames.
            source.frames += 1024;
        }
        Ok((!piece.is_empty()).then_some(piece))
    }
}

/// A caller's source as the parsers take it.
struct Source<R> {
    input: R,
    len: u64,
}

impl<R: Read + Seek> Source<R> {
    fn new(mut input: R) -> io::Result<Self> {
        let start = input.stream_position()?;
        let len = input.seek(SeekFrom::End(0))?;
        input.seek(SeekFrom::Start(start))?;
        Ok(Self { input, len })
    }
}

impl<R: Read> Read for Source<R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.input.read(buffer)
    }
}

impl<R: Seek> Seek for Source<R> {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        self.input.seek(to)
    }
}

impl<R: Read + Seek + Send + Sync> MediaSource for Source<R> {
    fn is_seekable(&self) -> bool {
        true
    }

    fn byte_len(&self) -> Option<u64> {
        Some(self.len)
    }
}

fn check_channels(count: usize) -> Result<usize, DecodeError> {
    if (1..=MAX_CHANNELS).contains(&count) {
        Ok(count)
    } else {
        Err(DecodeError::Channels(count))
    }
}
