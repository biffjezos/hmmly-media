use std::collections::VecDeque;

use crate::filter::Filter;
use crate::{
    AudioError, MAX_CHANNELS, MAX_DURATION_SECONDS, MAX_SAMPLE_RATE, MIN_SAMPLE_RATE, Planar,
};

/// Input frames taken in before output is produced, to bound the buffer.
const BLOCK_FRAMES: usize = 4096;

/// Streaming band-limited resampler for one stream. Push long audio in chunks:
/// each call returns all output it completes, up to 24 times the input.
///
/// The result does not depend on how the input is cut into chunks. Equal rates
/// copy the samples unchanged. The first and last samples are repeated past the
/// ends. Output has `round(input_frames * target / source)` frames.
#[derive(Debug)]
pub struct Resampler {
    source: u32,
    target: u32,
    /// `None` when the rates are equal.
    filter: Option<Filter>,
    /// Buffered input, one queue per channel.
    buffer: Vec<VecDeque<f32>>,
    first: Vec<f32>,
    /// Absolute index of the first buffered frame.
    base: u64,
    received: u64,
    produced: u64,
    max_frames: u64,
}

impl Resampler {
    /// A resampler from `source` to `target` Hz for `channels` channels.
    ///
    /// # Errors
    ///
    /// [`AudioError::SampleRate`] or [`AudioError::Channels`] for values outside
    /// the crate's limits.
    pub fn new(source: u32, target: u32, channels: usize) -> Result<Self, AudioError> {
        for rate in [source, target] {
            if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&rate) {
                return Err(AudioError::SampleRate(rate));
            }
        }
        if !(1..=MAX_CHANNELS).contains(&channels) {
            return Err(AudioError::Channels(channels));
        }
        Ok(Self {
            source,
            target,
            filter: (source != target).then(|| Filter::new(source, target)),
            buffer: vec![VecDeque::new(); channels],
            first: vec![0.0; channels],
            base: 0,
            received: 0,
            produced: 0,
            max_frames: u64::from(source) * u64::from(MAX_DURATION_SECONDS),
        })
    }

    /// Take the next chunk of interleaved frames and return the output that is
    /// complete so far. A rejected chunk leaves the resampler unchanged.
    ///
    /// # Errors
    ///
    /// [`AudioError::PartialFrame`], [`AudioError::NonFinite`] or
    /// [`AudioError::TooLong`].
    pub fn push_interleaved(&mut self, samples: &[f32]) -> Result<Planar, AudioError> {
        let channels = self.buffer.len();
        if !samples.len().is_multiple_of(channels) {
            return Err(AudioError::PartialFrame);
        }
        let frames = u64::try_from(samples.len() / channels).map_err(|_| AudioError::TooLong)?;
        if frames > self.max_frames - self.received {
            return Err(AudioError::TooLong);
        }
        if !samples.iter().all(|s| s.is_finite()) {
            return Err(AudioError::NonFinite);
        }
        let mut out = Planar::empty(channels);
        for block in samples.chunks(BLOCK_FRAMES * channels) {
            for frame in block.chunks_exact(channels) {
                if self.received == 0 {
                    self.first.copy_from_slice(frame);
                }
                for (queue, &sample) in self.buffer.iter_mut().zip(frame) {
                    queue.push_back(sample);
                }
                self.received += 1;
            }
            self.drain(&mut out, false);
        }
        Ok(out)
    }

    /// End the stream and return the remaining output.
    #[must_use]
    pub fn finish(mut self) -> Planar {
        let mut out = Planar::empty(self.buffer.len());
        self.drain(&mut out, true);
        out
    }

    /// Produce every output frame whose input has arrived, or all that are left
    /// when the stream has `ended`.
    fn drain(&mut self, out: &mut Planar, ended: bool) {
        let source = u64::from(self.source);
        let target = u64::from(self.target);
        let total = (self.received * target + source / 2) / source;
        let half = self.filter.as_ref().map_or(0, |f| u64::from(f.half()));
        while self.received > 0 && self.produced < total {
            let position = self.produced * source;
            let centre = position / target;
            if !ended && centre + half >= self.received {
                break;
            }
            // The remainder is below `target`, so it fits.
            let remainder = u32::try_from(position % target).unwrap_or(0);
            let Self {
                filter,
                buffer,
                first,
                base,
                received,
                ..
            } = self;
            // Past either end the edge sample repeats.
            let at = |queue: &VecDeque<f32>, edge: f32, index: Option<u64>| match index {
                None => edge,
                Some(index) => {
                    let index = index.min(*received - 1);
                    usize::try_from(index.saturating_sub(*base))
                        .ok()
                        .and_then(|i| queue.get(i))
                        .copied()
                        .unwrap_or(edge)
                }
            };
            match filter {
                None => {
                    for (i, queue) in buffer.iter().enumerate() {
                        out.channel_mut(i).push(at(queue, first[i], Some(centre)));
                    }
                }
                Some(filter) => {
                    let weights = filter.weights(remainder);
                    for (i, queue) in buffer.iter().enumerate() {
                        let mut sum = 0.0;
                        for (offset, &weight) in (centre + 1..).zip(weights) {
                            sum += weight * at(queue, first[i], offset.checked_sub(half));
                        }
                        out.channel_mut(i).push(sum);
                    }
                }
            }
            self.produced += 1;
        }
        // Drop input no later output needs.
        let needed = (self.produced * source / target).saturating_sub(half);
        while self.base < needed && self.buffer.iter().all(|q| q.len() > 1) {
            for queue in &mut self.buffer {
                queue.pop_front();
            }
            self.base += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::to_f32;

    fn tone(rate: u32, hz: f32, frames: u32) -> Vec<f32> {
        (0..frames)
            .map(|i| (std::f32::consts::TAU * hz * to_f32(i) / to_f32(rate)).sin())
            .collect()
    }

    fn run(
        source: u32,
        target: u32,
        channels: usize,
        input: &[f32],
        chunk: usize,
    ) -> Vec<Vec<f32>> {
        let mut r = Resampler::new(source, target, channels).unwrap();
        let mut all = vec![Vec::new(); channels];
        let mut parts: Vec<Planar> = input
            .chunks(chunk * channels)
            .map(|c| r.push_interleaved(c).unwrap())
            .collect();
        parts.push(r.finish());
        for part in parts {
            for (i, channel) in all.iter_mut().enumerate() {
                channel.extend_from_slice(part.channel(i).unwrap());
            }
        }
        all
    }

    #[test]
    fn output_length_follows_the_ratio() {
        for (source, target, frames, expected) in [
            (44_100, 48_000, 441, 480),
            (192_000, 48_000, 400, 100),
            (8_000, 48_000, 10, 60),
            (48_000, 8_000, 7, 1),
        ] {
            let input = vec![0.0; frames];
            assert_eq!(run(source, target, 1, &input, 64)[0].len(), expected);
        }
        assert_eq!(run(44_100, 48_000, 1, &[], 64)[0].len(), 0);
    }

    #[test]
    fn equal_rates_copy_both_channels() {
        let input: Vec<f32> = tone(48_000, 100.0, 200);
        let out = run(48_000, 48_000, 2, &input, 7);
        for (i, frame) in input.chunks_exact(2).enumerate() {
            assert_eq!(
                [out[0][i].to_bits(), out[1][i].to_bits()],
                [frame[0].to_bits(), frame[1].to_bits()]
            );
        }
    }

    #[test]
    fn chunking_does_not_change_the_result() {
        let frames = if cfg!(miri) { 120 } else { 5_000 };
        let input = tone(44_100, 1_000.0, frames);
        let whole = run(44_100, 48_000, 2, &input, usize::MAX / 4);
        for chunk in [1, 3, 97] {
            let parts = run(44_100, 48_000, 2, &input, chunk);
            // Miri perturbs `sin` and `cos`, so each resampler's weights differ
            // in the last bits there.
            let tolerance = if cfg!(miri) { 1e-4 } else { 0.0 };
            for (a, b) in parts.iter().zip(&whole) {
                assert_eq!(a.len(), b.len(), "chunk {chunk}");
                assert!(
                    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tolerance),
                    "chunk {chunk}"
                );
            }
        }
    }

    #[test]
    fn a_constant_stays_constant() {
        let out = run(22_050, 48_000, 1, &[0.5; 100], 9);
        assert!(out[0].iter().all(|s| (s - 0.5).abs() < 1e-5));
    }

    #[test]
    fn a_tone_in_the_pass_band_is_kept() {
        let frames = if cfg!(miri) { 200 } else { 4_410 };
        let out = run(44_100, 48_000, 1, &tone(44_100, 1_000.0, frames), 512);
        let expected = tone(48_000, 1_000.0, u32::try_from(out[0].len()).unwrap());
        for i in 40..out[0].len() - 40 {
            assert!((out[0][i] - expected[i]).abs() < 0.01, "frame {i}");
        }
    }

    #[test]
    fn a_tone_above_the_new_nyquist_is_removed() {
        let frames = if cfg!(miri) { 800 } else { 19_200 };
        let out = run(192_000, 48_000, 1, &tone(192_000, 40_000.0, frames), 512);
        for (i, s) in out[0].iter().enumerate().take(out[0].len() - 20).skip(20) {
            assert!(s.abs() < 0.02, "frame {i}: {s}");
        }
    }

    #[test]
    fn mono_becomes_stereo_and_stereo_is_kept() {
        let mut r = Resampler::new(48_000, 48_000, 1).unwrap();
        let stereo = r
            .push_interleaved(&[0.1, 0.2])
            .unwrap()
            .into_stereo()
            .unwrap();
        assert_eq!(stereo.channel_count(), 2);
        assert_eq!(stereo.channel(0), stereo.channel(1));
        assert_eq!(stereo.clone().into_stereo().unwrap(), stereo);
    }

    #[test]
    fn bad_values_are_errors() {
        assert_eq!(
            Resampler::new(7_999, 48_000, 1).unwrap_err(),
            AudioError::SampleRate(7_999)
        );
        assert_eq!(
            Resampler::new(48_000, 192_001, 1).unwrap_err(),
            AudioError::SampleRate(192_001)
        );
        for channels in [0, 3] {
            assert_eq!(
                Resampler::new(48_000, 48_000, channels).unwrap_err(),
                AudioError::Channels(channels)
            );
        }
        let mut r = Resampler::new(48_000, 48_000, 2).unwrap();
        assert_eq!(r.push_interleaved(&[0.0]), Err(AudioError::PartialFrame));
        for bad in [f32::NAN, f32::INFINITY] {
            assert_eq!(r.push_interleaved(&[0.0, bad]), Err(AudioError::NonFinite));
        }
        r.max_frames = 2;
        assert_eq!(r.push_interleaved(&[0.0; 6]), Err(AudioError::TooLong));
        assert_eq!(r.push_interleaved(&[0.0; 4]).unwrap().frames(), 2);
        assert_eq!(r.push_interleaved(&[0.0; 2]), Err(AudioError::TooLong));
    }
}
