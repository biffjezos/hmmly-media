//! Audio preparation shared by `HMMly` projects: streaming resampling and
//! mono-to-stereo remixing and `EnCodec` framing of `f32` PCM, and WAV output and the
//! `FMSKPCM1` upload format. The `decode` feature reads audio files, the
//! `spectrogram` feature computes spectra.
//!
//! Layouts are explicit: samples go in **interleaved**
//! ([`Resampler::push_interleaved`]) and come out **planar** ([`Planar`]).

#[cfg(feature = "decode")]
pub mod decode;
pub mod encodec;
mod error;
mod filter;
mod mix;
pub mod pcm;
mod planar;
mod resample;
#[cfg(feature = "spectrogram")]
pub mod spectrogram;
pub mod wav;

pub use error::AudioError;
pub use planar::Planar;
pub use resample::Resampler;

/// Lowest sample rate accepted, in Hz.
pub const MIN_SAMPLE_RATE: u32 = 8_000;
/// Highest sample rate accepted, in Hz.
pub const MAX_SAMPLE_RATE: u32 = 192_000;
/// Most channels accepted.
pub const MAX_CHANNELS: usize = 2;
/// Longest input accepted, in seconds of source audio.
pub const MAX_DURATION_SECONDS: u32 = 3_600;
