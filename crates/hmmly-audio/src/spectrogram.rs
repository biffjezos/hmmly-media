//! Magnitude spectra of a mono signal.

use rustfft::FftPlanner;
use rustfft::num_complex::Complex;

use crate::filter::to_f32;
use crate::mix::mean;
use crate::pcm::MAX_SOURCE_CHANNELS;
use crate::{AudioError, MAX_DURATION_SECONDS, MAX_SAMPLE_RATE, MIN_SAMPLE_RATE};

/// Shortest window accepted, in samples.
pub const MIN_WINDOW: usize = 8;
/// Longest window accepted, in samples.
pub const MAX_WINDOW: usize = 65_536;
/// Most values one call returns.
pub const MAX_VALUES: usize = 1 << 26;

/// Frames of magnitudes, one after another.
#[derive(Clone, Debug, PartialEq)]
pub struct Spectrogram {
    /// Values per frame: `window / 2 + 1`.
    pub bins: usize,
    /// `bins` magnitudes for each frame, each divided by the window length.
    pub values: Vec<f32>,
}

/// The spectra of Hann-windowed pieces of `samples`, `hop` samples apart. A
/// signal with more than `max_frames` of them keeps every n-th, spread over its
/// length. A signal shorter than the window gives no frames.
///
/// # Errors
///
/// [`AudioError::Parameters`] unless `window` is within [`MIN_WINDOW`]`..=`
/// [`MAX_WINDOW`] and `hop` and `max_frames` are positive,
/// [`AudioError::NonFinite`], or [`AudioError::TooLong`] if the result would
/// have more than [`MAX_VALUES`] values.
pub fn spectrogram(
    samples: &[f32],
    window: usize,
    hop: usize,
    max_frames: usize,
) -> Result<Spectrogram, AudioError> {
    if !(MIN_WINDOW..=MAX_WINDOW).contains(&window) || hop == 0 || max_frames == 0 {
        return Err(AudioError::Parameters);
    }
    if !samples.iter().all(|s| s.is_finite()) {
        return Err(AudioError::NonFinite);
    }
    let bins = window / 2 + 1;
    let Some(spare) = samples.len().checked_sub(window) else {
        return Ok(Spectrogram {
            bins,
            values: Vec::new(),
        });
    };
    let total = (spare / hop).checked_add(1).ok_or(AudioError::TooLong)?;
    let stride = total.div_ceil(max_frames).max(1);
    let size = total
        .div_ceil(stride)
        .checked_mul(bins)
        .filter(|&size| size <= MAX_VALUES)
        .ok_or(AudioError::TooLong)?;

    let as_f32 = |n: usize| to_f32(u32::try_from(n).unwrap_or(u32::MAX));
    let length = as_f32(window);
    let last = as_f32(window - 1);
    let hann: Vec<f32> = (0..window)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * as_f32(i) / last).cos())
        .collect();
    let fft = FftPlanner::<f32>::new().plan_fft_forward(window);
    let mut buffer = vec![Complex { re: 0.0, im: 0.0 }; window];
    let mut values = Vec::with_capacity(size);
    for frame in (0..total).step_by(stride) {
        // `frame * hop` is at most `spare`.
        let piece = &samples[frame * hop..][..window];
        for ((value, &sample), &weight) in buffer.iter_mut().zip(piece).zip(&hann) {
            *value = Complex {
                re: sample * weight,
                im: 0.0,
            };
        }
        fft.process(&mut buffer);
        values.extend(buffer.iter().take(bins).map(|c| c.norm() / length));
    }
    if !values.iter().all(|v| v.is_finite()) {
        return Err(AudioError::NonFinite);
    }
    Ok(Spectrogram { bins, values })
}

/// The model input made from a recording: the channels averaged, brought to
/// `target_rate` by taking the nearest earlier sample (no filtering), its
/// [`spectrogram`], and `ln(1 + x)` of every magnitude.
///
/// # Errors
///
/// [`AudioError::Channels`] for none or more than
/// [`MAX_SOURCE_CHANNELS`], [`AudioError::PartialFrame`] for channels of
/// unequal length, [`AudioError::SampleRate`] for a `source_rate` outside the
/// crate's limits or a `target_rate` of zero or above [`MAX_SAMPLE_RATE`],
/// [`AudioError::TooLong`] above [`MAX_DURATION_SECONDS`], and the errors of
/// [`spectrogram`].
pub fn spectral_frames(
    channels: &[&[f32]],
    source_rate: u32,
    target_rate: u32,
    window: usize,
    hop: usize,
    max_frames: usize,
) -> Result<Spectrogram, AudioError> {
    if !(1..=MAX_SOURCE_CHANNELS).contains(&channels.len()) {
        return Err(AudioError::Channels(channels.len()));
    }
    let length = channels[0].len();
    if channels.iter().any(|c| c.len() != length) {
        return Err(AudioError::PartialFrame);
    }
    if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&source_rate) {
        return Err(AudioError::SampleRate(source_rate));
    }
    if !(1..=MAX_SAMPLE_RATE).contains(&target_rate) {
        return Err(AudioError::SampleRate(target_rate));
    }
    let (from, to) = (u64::from(source_rate), u64::from(target_rate));
    if length as u64 > from * u64::from(MAX_DURATION_SECONDS) {
        return Err(AudioError::TooLong);
    }
    // At most 3600 * 192 000 samples, so the products fit.
    let count = usize::try_from(length as u64 * to / from).map_err(|_| AudioError::TooLong)?;
    let signal: Vec<f32> = (0..count as u64)
        .map(|i| {
            // Below `length`, which is a `usize`.
            let at = usize::try_from(i * from / to).unwrap_or(usize::MAX);
            mean(channels.iter(), at)
        })
        .collect();
    let mut out = spectrogram(&signal, window, hop, max_frames)?;
    for value in &mut out.values {
        *value = value.ln_1p();
    }
    Ok(out)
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
        let many = vec![0.0; MAX_VALUES / 5 + 100];
        assert_eq!(
            spectrogram(&many, 8, 1, usize::MAX),
            Err(AudioError::TooLong)
        );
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
