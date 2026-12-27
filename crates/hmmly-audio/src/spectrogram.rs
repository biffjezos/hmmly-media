//! Magnitude spectra of a mono signal, of a whole recording at once or piece
//! by piece.

use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use crate::filter::to_f32;
use crate::mix::mean;
use crate::pcm::MAX_SOURCE_CHANNELS;
use crate::{AudioError, MAX_SAMPLE_RATE, MIN_SAMPLE_RATE};

/// Shortest window accepted, in samples.
pub const MIN_WINDOW: usize = 8;
/// Longest window accepted, in samples.
pub const MAX_WINDOW: usize = 65_536;

/// Frames of magnitudes, one after another.
#[derive(Clone, Debug, PartialEq)]
pub struct Spectrogram {
    /// Values per frame: `window / 2 + 1`.
    pub bins: usize,
    /// `bins` magnitudes for each frame, each divided by the window length.
    pub values: Vec<f32>,
}

/// Cuts a signal that arrives in pieces into Hann-windowed frames and gives
/// their magnitudes.
struct Framer {
    window: usize,
    hop: usize,
    /// Keep every n-th frame.
    stride: usize,
    hann: Vec<f32>,
    fft: Arc<dyn Fft<f32>>,
    buffer: Vec<Complex<f32>>,
    /// Samples from the start of the next frame on.
    pending: Vec<f32>,
    /// Samples still to drop before the next frame starts.
    skip: usize,
    /// Number of the next frame.
    frame: usize,
}

impl Framer {
    fn new(window: usize, hop: usize) -> Result<Self, AudioError> {
        if !(MIN_WINDOW..=MAX_WINDOW).contains(&window) || hop == 0 {
            return Err(AudioError::Parameters);
        }
        let as_f32 = |n: usize| to_f32(u32::try_from(n).unwrap_or(u32::MAX));
        let last = as_f32(window - 1);
        Ok(Self {
            window,
            hop,
            stride: 1,
            hann: (0..window)
                .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * as_f32(i) / last).cos())
                .collect(),
            fft: FftPlanner::<f32>::new().plan_fft_forward(window),
            buffer: vec![Complex { re: 0.0, im: 0.0 }; window],
            pending: Vec::new(),
            skip: 0,
            frame: 0,
        })
    }

    fn bins(&self) -> usize {
        self.window / 2 + 1
    }

    /// Takes the next samples and returns the magnitudes of the frames they
    /// complete.
    fn push(&mut self, samples: &[f32]) -> Result<Vec<f32>, AudioError> {
        if !samples.iter().all(|s| s.is_finite()) {
            return Err(AudioError::NonFinite);
        }
        let skipped = self.skip.min(samples.len());
        self.skip -= skipped;
        let samples = &samples[skipped..];
        self.pending
            .try_reserve(samples.len())
            .map_err(|_| AudioError::TooLarge)?;
        self.pending.extend_from_slice(samples);

        let complete = self
            .pending
            .len()
            .checked_sub(self.window)
            .map_or(0, |spare| spare / self.hop + 1);
        let size = complete
            .div_ceil(self.stride)
            .checked_mul(self.bins())
            .ok_or(AudioError::TooLarge)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(size)
            .map_err(|_| AudioError::TooLarge)?;
        let length = to_f32(u32::try_from(self.window).unwrap_or(u32::MAX));
        let bins = self.bins();
        for index in 0..complete {
            if !(self.frame + index).is_multiple_of(self.stride) {
                continue;
            }
            // Within `pending`, as `index < complete`.
            let piece = &self.pending[index * self.hop..][..self.window];
            for ((value, &sample), &weight) in self.buffer.iter_mut().zip(piece).zip(&self.hann) {
                *value = Complex {
                    re: sample * weight,
                    im: 0.0,
                };
            }
            self.fft.process(&mut self.buffer);
            values.extend(self.buffer.iter().take(bins).map(|c| c.norm() / length));
        }
        if !values.iter().all(|v| v.is_finite()) {
            return Err(AudioError::NonFinite);
        }
        self.frame += complete;
        let used = complete.saturating_mul(self.hop);
        let dropped = used.min(self.pending.len());
        self.skip += used - dropped;
        self.pending.drain(..dropped);
        Ok(values)
    }
}

/// The spectra of Hann-windowed pieces of `samples`, `hop` samples apart. A
/// signal with more than `max_frames` of them keeps every n-th, spread over its
/// length. A signal shorter than the window gives no frames.
///
/// # Errors
///
/// [`AudioError::Parameters`] unless `window` is within [`MIN_WINDOW`]`..=`
/// [`MAX_WINDOW`] and `hop` and `max_frames` are positive,
/// [`AudioError::NonFinite`], or [`AudioError::TooLarge`] if the result does
/// not fit in memory.
pub fn spectrogram(
    samples: &[f32],
    window: usize,
    hop: usize,
    max_frames: usize,
) -> Result<Spectrogram, AudioError> {
    let mut framer = Framer::new(window, hop)?;
    framer.stride = stride(samples.len(), window, hop, max_frames)?;
    Ok(Spectrogram {
        bins: framer.bins(),
        values: framer.push(samples)?,
    })
}

/// Which frames of a signal of `length` samples are kept: every n-th.
fn stride(
    length: usize,
    window: usize,
    hop: usize,
    max_frames: usize,
) -> Result<usize, AudioError> {
    if max_frames == 0 {
        return Err(AudioError::Parameters);
    }
    let total = length
        .checked_sub(window)
        .map_or(0, |spare| spare / hop + 1);
    Ok(total.div_ceil(max_frames).max(1))
}

/// [`spectral_frames`] of a recording that arrives in pieces, of any length:
/// every frame is returned, by the call that completes it, and only the samples
/// later frames need are kept.
pub struct SpectralFrames {
    framer: Framer,
    channels: usize,
    from: u64,
    to: u64,
    /// Input samples of each channel taken so far.
    taken: u64,
    /// Samples at the target rate made so far.
    made: u64,
    /// The channels averaged, from input sample `kept_from` on.
    kept: Vec<f32>,
    kept_from: u64,
    failed: Option<AudioError>,
}

impl SpectralFrames {
    /// Starts a recording of `channels` channels at `source_rate`.
    ///
    /// # Errors
    ///
    /// [`AudioError::Channels`] for none or more than
    /// [`MAX_SOURCE_CHANNELS`], [`AudioError::SampleRate`] for a
    /// `source_rate` outside the crate's limits or a `target_rate` of zero or
    /// above [`MAX_SAMPLE_RATE`], and [`AudioError::Parameters`] unless
    /// `window` is within [`MIN_WINDOW`]`..=`[`MAX_WINDOW`] and `hop` is
    /// positive.
    pub fn new(
        source_rate: u32,
        channels: usize,
        target_rate: u32,
        window: usize,
        hop: usize,
    ) -> Result<Self, AudioError> {
        check(channels, source_rate, target_rate)?;
        Ok(Self {
            framer: Framer::new(window, hop)?,
            channels,
            from: u64::from(source_rate),
            to: u64::from(target_rate),
            taken: 0,
            made: 0,
            kept: Vec::new(),
            kept_from: 0,
            failed: None,
        })
    }

    /// Takes the next piece, one slice per channel, and returns the frames it
    /// completes.
    ///
    /// # Errors
    ///
    /// [`AudioError::Channels`] for another number of channels,
    /// [`AudioError::PartialFrame`] for channels of unequal length,
    /// [`AudioError::NonFinite`] or [`AudioError::TooLarge`]. After an error
    /// every later call returns it again.
    pub fn push(&mut self, channels: &[&[f32]]) -> Result<Spectrogram, AudioError> {
        if let Some(error) = self.failed {
            return Err(error);
        }
        let result = self.take(channels);
        if let Err(error) = result {
            self.failed = Some(error);
        }
        result
    }

    /// Ends the recording and returns the frames not returned yet. Every frame
    /// is complete as soon as its samples are pushed, so there are none.
    ///
    /// # Errors
    ///
    /// The error an earlier [`push`](Self::push) returned.
    pub fn finish(mut self) -> Result<Spectrogram, AudioError> {
        let none: [f32; 0] = [];
        self.push(&vec![&none[..]; self.channels])
    }

    fn take(&mut self, channels: &[&[f32]]) -> Result<Spectrogram, AudioError> {
        if channels.len() != self.channels {
            return Err(AudioError::Channels(channels.len()));
        }
        let length = channels[0].len();
        if channels.iter().any(|c| c.len() != length) {
            return Err(AudioError::PartialFrame);
        }
        self.kept
            .try_reserve(length)
            .map_err(|_| AudioError::TooLarge)?;
        self.kept
            .extend((0..length).map(|at| mean(channels.iter(), at)));
        self.taken = self
            .taken
            .checked_add(length as u64)
            .ok_or(AudioError::TooLarge)?;
        // Sample `i` at the target rate is input sample `i * from / to`.
        let end = self
            .taken
            .checked_mul(self.to)
            .ok_or(AudioError::TooLarge)?
            / self.from;
        let count = usize::try_from(end - self.made).map_err(|_| AudioError::TooLarge)?;
        let mut signal = Vec::new();
        signal
            .try_reserve_exact(count)
            .map_err(|_| AudioError::TooLarge)?;
        // `i * from` is below `taken * to`, and `i * from / to` is at least
        // `kept_from` and below `taken`.
        signal.extend((self.made..end).map(|i| {
            let at = usize::try_from(i * self.from / self.to - self.kept_from);
            self.kept[at.unwrap_or(usize::MAX)]
        }));
        self.made = end;
        let next = (u128::from(end) * u128::from(self.from) / u128::from(self.to))
            .min(u128::from(self.taken));
        let next = u64::try_from(next).map_err(|_| AudioError::TooLarge)?;
        let used = usize::try_from(next - self.kept_from).map_err(|_| AudioError::TooLarge)?;
        self.kept.drain(..used);
        self.kept_from = next;

        let mut values = self.framer.push(&signal)?;
        for value in &mut values {
            *value = value.ln_1p();
        }
        Ok(Spectrogram {
            bins: self.framer.bins(),
            values,
        })
    }
}

fn check(channels: usize, source_rate: u32, target_rate: u32) -> Result<(), AudioError> {
    if !(1..=MAX_SOURCE_CHANNELS).contains(&channels) {
        return Err(AudioError::Channels(channels));
    }
    if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&source_rate) {
        return Err(AudioError::SampleRate(source_rate));
    }
    if !(1..=MAX_SAMPLE_RATE).contains(&target_rate) {
        return Err(AudioError::SampleRate(target_rate));
    }
    Ok(())
}

/// The model input made from a recording: the channels averaged, brought to
/// `target_rate` by taking the nearest earlier sample (no filtering), its
/// [`spectrogram`], and `ln(1 + x)` of every magnitude. [`SpectralFrames`] does
/// the same piece by piece.
///
/// # Errors
///
/// [`AudioError::Channels`] for none or more than
/// [`MAX_SOURCE_CHANNELS`], [`AudioError::PartialFrame`] for channels of
/// unequal length, [`AudioError::SampleRate`] for a `source_rate` outside the
/// crate's limits or a `target_rate` of zero or above [`MAX_SAMPLE_RATE`],
/// and the errors of [`spectrogram`].
pub fn spectral_frames(
    channels: &[&[f32]],
    source_rate: u32,
    target_rate: u32,
    window: usize,
    hop: usize,
    max_frames: usize,
) -> Result<Spectrogram, AudioError> {
    let mut frames = SpectralFrames::new(source_rate, channels.len(), target_rate, window, hop)?;
    let count = (channels[0].len() as u64)
        .checked_mul(frames.to)
        .and_then(|samples| usize::try_from(samples / frames.from).ok())
        .ok_or(AudioError::TooLarge)?;
    frames.framer.stride = stride(count, window, hop, max_frames)?;
    frames.push(channels)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_values_of_the_maths_it_replaces() {
        // Printed by the app's wasm crate for this input, window 16, hop 8 and
        // at most 3 frames.
        let expected = [
            0.060_733_534,
            0.019_512_167,
            0.062_701_25,
            0.055_077_013,
            0.036_083_15,
            0.034_234_587,
            0.026_636_638,
            0.029_219_873,
            0.024_165_042,
            0.059_498_824,
            0.030_352_227,
            0.064_644_81,
            0.044_340_75,
            0.024_762_033,
            0.033_287_96,
            0.011_594_418,
            0.030_452_183,
            0.005_868_502_f32,
        ];
        let samples: Vec<f32> = (0..40_u8).map(|i| f32::from(i % 7) / 8.0 - 0.25).collect();
        let got = spectrogram(&samples, 16, 8, 3).unwrap();
        assert_eq!((got.bins, got.values.len()), (9, expected.len()));
        for (a, b) in got.values.iter().zip(expected) {
            assert!((a - b).abs() < 1e-6, "{a} {b}");
        }
    }

    #[test]
    fn a_long_signal_keeps_every_nth_frame() {
        let samples: Vec<f32> = (0..100_u8).map(f32::from).collect();
        let all = spectrogram(&samples, 8, 4, 1_000).unwrap();
        assert_eq!((all.bins, all.values.len()), (5, 24 * 5));
        let few = spectrogram(&samples, 8, 4, 10).unwrap();
        let expected: Vec<f32> = all.values.chunks(5).step_by(3).flatten().copied().collect();
        assert_eq!(few.values, expected);
    }

    /// Pieces of every size give the frames of the whole, at rates up and down
    /// and hops shorter and longer than the window.
    #[test]
    fn pieces_give_the_frames_of_the_whole() {
        let left: Vec<f32> = (0..5_000_u16).map(|i| f32::from(i % 97) / 97.0).collect();
        let right: Vec<f32> = (0..5_000_u16).map(|i| f32::from(i % 31) / 31.0).collect();
        for (from, to) in [(44_100, 16_000), (8_000, 48_000), (48_000, 48_000)] {
            for (window, hop) in [(64, 16), (64, 64), (16, 101)] {
                let whole =
                    spectral_frames(&[&left, &right], from, to, window, hop, usize::MAX).unwrap();
                assert!(!whole.values.is_empty());
                for piece in [1, 7, 1_000, 5_000] {
                    let mut frames = SpectralFrames::new(from, 2, to, window, hop).unwrap();
                    let mut values = Vec::new();
                    for (l, r) in left.chunks(piece).zip(right.chunks(piece)) {
                        values.extend(frames.push(&[l, r]).unwrap().values);
                    }
                    values.extend(frames.finish().unwrap().values);
                    assert!(values == whole.values, "{from} {to} {window} {hop} {piece}");
                }
            }
        }
    }

    #[test]
    fn a_failed_recording_stays_failed() {
        let mut frames = SpectralFrames::new(8_000, 1, 8_000, 8, 4).unwrap();
        assert_eq!(frames.push(&[&[f32::NAN]]), Err(AudioError::NonFinite));
        assert_eq!(frames.push(&[&[0.0]]), Err(AudioError::NonFinite));
        assert_eq!(frames.finish(), Err(AudioError::NonFinite));
    }

    #[test]
    fn bad_input_is_an_error() {
        let samples = vec![0.5; 100];
        for (window, hop, frames) in [(7, 1, 1), (MAX_WINDOW + 1, 1, 1), (8, 0, 1), (8, 1, 0)] {
            assert_eq!(
                spectrogram(&samples, window, hop, frames),
                Err(AudioError::Parameters)
            );
        }
        assert_eq!(
            spectrogram(&[f32::NAN; 8], 8, 1, 1),
            Err(AudioError::NonFinite)
        );
        assert_eq!(
            spectrogram(&[f32::MAX; 64], 64, 1, 1),
            Err(AudioError::NonFinite)
        );
        let short = spectrogram(&samples[..7], 8, 1, 1).unwrap();
        assert!(short.values.is_empty());
        assert!(spectrogram(&samples, 8, usize::MAX, usize::MAX).is_ok());
    }

    #[test]
    fn spectral_frames_average_then_step_down_then_take_the_logarithm() {
        let left: Vec<f32> = (0..90_u8).map(|i| f32::from(i % 7) / 8.0).collect();
        let right: Vec<f32> = (0..90_u8).map(|i| f32::from(i % 5) / -8.0).collect();
        let got = spectral_frames(&[&left, &right], 48_000, 16_000, 16, 4, 100).unwrap();
        let signal: Vec<f32> = (0..30)
            .map(|i| left[i * 3] / 2.0 + right[i * 3] / 2.0)
            .collect();
        let plain = spectrogram(&signal, 16, 4, 100).unwrap();
        let expected: Vec<f32> = plain.values.iter().map(|v| v.ln_1p()).collect();
        assert_eq!((got.bins, got.values), (9, expected));
    }

    #[test]
    fn spectral_frames_refuse_bad_input() {
        let a = [0.0_f32; 16];
        let run = |channels: &[&[f32]], from, to| spectral_frames(channels, from, to, 8, 4, 10);
        assert_eq!(run(&[], 8_000, 8_000), Err(AudioError::Channels(0)));
        assert_eq!(
            run(&[&a, &a[1..]], 8_000, 8_000),
            Err(AudioError::PartialFrame)
        );
        assert_eq!(run(&[&a], 7_999, 8_000), Err(AudioError::SampleRate(7_999)));
        assert_eq!(run(&[&a], 8_000, 0), Err(AudioError::SampleRate(0)));
        let nan = [f32::NAN; 16];
        assert_eq!(run(&[&nan], 8_000, 8_000), Err(AudioError::NonFinite));
    }
}
