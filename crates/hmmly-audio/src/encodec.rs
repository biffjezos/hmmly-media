//! Framing for the `EnCodec` 48 kHz model: one-second stereo segments with 1%
//! overlap, each divided by its loudness.

use crate::{AudioError, MAX_DURATION_SECONDS, Planar};

/// Sample rate of the model, in Hz.
pub const SAMPLE_RATE: u32 = 48_000;
/// Samples per channel in a full frame.
pub const SEGMENT: usize = 48_000;
/// Distance between the starts of two frames.
pub const STRIDE: usize = 47_520;

/// One stereo frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    /// Start of the frame in the whole signal, in samples per channel.
    pub offset: usize,
    /// What the samples were divided by.
    pub scale: f32,
    /// Two channels of at most [`SEGMENT`] samples.
    pub samples: Planar,
}

/// Cuts a stereo 48 kHz stream into normalised frames. The result does not
/// depend on how the input is cut into pieces. Push long audio in pieces: each
/// call returns all frames it completes.
#[derive(Debug)]
pub struct Framer {
    /// Input from `offset` on.
    pending: [Vec<f32>; 2],
    offset: usize,
    received: usize,
    max_samples: usize,
}

impl Default for Framer {
    fn default() -> Self {
        Self::new()
    }
}

impl Framer {
    /// An empty framer.
    #[must_use]
    pub fn new() -> Self {
        let seconds = usize::try_from(MAX_DURATION_SECONDS).unwrap_or(usize::MAX);
        let rate = usize::try_from(SAMPLE_RATE).unwrap_or(usize::MAX);
        Self {
            pending: [Vec::new(), Vec::new()],
            offset: 0,
            received: 0,
            max_samples: seconds.saturating_mul(rate),
        }
    }

    /// Take the next piece of stereo audio and return the full frames that are
    /// complete. A rejected piece leaves the framer unchanged.
    ///
    /// # Errors
    ///
    /// [`AudioError::Channels`] unless the audio is stereo,
    /// [`AudioError::TooLong`] or [`AudioError::NonFinite`].
    pub fn push(&mut self, audio: &Planar) -> Result<Vec<Frame>, AudioError> {
        let (Some(left), Some(right), 2) =
            (audio.channel(0), audio.channel(1), audio.channel_count())
        else {
            return Err(AudioError::Channels(audio.channel_count()));
        };
        if left.len() > self.max_samples - self.received {
            return Err(AudioError::TooLong);
        }
        if !left.iter().chain(right).all(|s| s.is_finite()) {
            return Err(AudioError::NonFinite);
        }
        self.received += left.len();
        self.pending[0].extend_from_slice(left);
        self.pending[1].extend_from_slice(right);
        let mut frames = Vec::new();
        let mut start = 0;
        while self.pending[0].len() - start >= SEGMENT {
            frames.push(self.frame(start, SEGMENT));
            start += STRIDE;
        }
        for channel in &mut self.pending {
            channel.drain(..start);
        }
        Ok(frames)
    }

    /// End the stream and return the remaining, shorter frames. A frame starts
    /// at every multiple of [`STRIDE`] below the signal's length.
    #[must_use]
    pub fn finish(mut self) -> Vec<Frame> {
        let mut frames = Vec::new();
        let length = self.pending[0].len();
        for start in (0..length).step_by(STRIDE) {
            frames.push(self.frame(start, SEGMENT.min(length - start)));
        }
        frames
    }

    /// The frame of `length` samples from `start` in the pending input, which is
    /// at `self.offset` in the signal. Moves `self.offset` on by one stride.
    fn frame(&mut self, start: usize, length: usize) -> Frame {
        let mut channels: Vec<Vec<f32>> = self
            .pending
            .iter()
            .map(|c| c[start..start + length].to_vec())
            .collect();
        let scale = loudness(&channels[0], &channels[1]);
        for sample in channels.iter_mut().flatten() {
            *sample /= scale;
        }
        let frame = Frame {
            offset: self.offset,
            scale,
            samples: Planar::from_valid(channels),
        };
        self.offset += STRIDE;
        frame
    }
}

/// `1e-8` plus the root mean square of the mono mix.
fn loudness(left: &[f32], right: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    let mut count = 0.0_f32;
    // Scale by the peak so that squaring cannot overflow.
    let peak = left
        .iter()
        .chain(right)
        .fold(0.0_f32, |peak, s| peak.max(s.abs()));
    if peak > 0.0 {
        for (&l, &r) in left.iter().zip(right) {
            let mono = f32::midpoint(l / peak, r / peak);
            sum += mono * mono;
            count += 1.0;
        }
    }
    1e-8 + if count > 0.0 {
        peak * (sum / count).sqrt()
    } else {
        0.0
    }
}

/// Undo the framing of decoded frames: multiply each by its scale and blend the
/// overlaps with triangular weights. Trim each decoded frame to the length of
/// the frame that was encoded before passing it here.
///
/// # Errors
///
/// [`AudioError::Frames`] if the frames do not form a signal made by
/// [`Framer`], [`AudioError::Channels`], [`AudioError::TooLong`] or
/// [`AudioError::NonFinite`].
pub fn overlap_add(frames: &[Frame]) -> Result<Planar, AudioError> {
    let Some(first) = frames.first() else {
        return Ok(Planar::from_valid(vec![Vec::new(), Vec::new()]));
    };
    let width = first.samples.frames();
    let limit = Framer::new().max_samples;
    if frames.len() > limit.div_ceil(STRIDE) {
        return Err(AudioError::TooLong);
    }
    for (index, frame) in frames.iter().enumerate() {
        let length = frame.samples.frames();
        let last = index + 1 == frames.len();
        if frame.samples.channel_count() != 2 {
            return Err(AudioError::Channels(frame.samples.channel_count()));
        }
        if frame.offset != index * STRIDE
            || length == 0
            || length > width.min(SEGMENT)
            || (!last && length < STRIDE)
        {
            return Err(AudioError::Frames);
        }
        if !frame.scale.is_finite() {
            return Err(AudioError::NonFinite);
        }
    }
    let total = frames.last().map_or(0, |f| f.offset + f.samples.frames());
    // A short last frame must not end before an earlier one.
    if frames.iter().any(|f| f.offset + f.samples.frames() > total) {
        return Err(AudioError::Frames);
    }
    // Triangle over the first frame's length, never zero at its ends.
    let span = to_f32(width + 1);
    let weights: Vec<f32> = (0..width)
        .map(|i| 0.5 - (to_f32(i + 1) / span - 0.5).abs())
        .collect();
    let mut out = vec![vec![0.0_f32; total]; 2];
    let mut sum = vec![0.0_f32; total];
    for frame in frames {
        for (channel, target) in out.iter_mut().enumerate() {
            let samples = frame.samples.channel(channel).unwrap_or_default();
            for ((o, &s), &w) in target[frame.offset..].iter_mut().zip(samples).zip(&weights) {
                *o += w * s * frame.scale;
            }
        }
        for (total, &w) in sum[frame.offset..][..frame.samples.frames()]
            .iter_mut()
            .zip(&weights)
        {
            *total += w;
        }
    }
    for channel in &mut out {
        for (sample, &weight) in channel.iter_mut().zip(&sum) {
            *sample /= weight;
            if !sample.is_finite() {
                return Err(AudioError::NonFinite);
            }
        }
    }
    Ok(Planar::from_valid(out))
}

fn to_f32(value: usize) -> f32 {
    crate::filter::to_f32(u32::try_from(value).unwrap_or(u32::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signal(length: usize) -> Planar {
        let left: Vec<f32> = (0..length).map(|i| to_f32(i % 101) / 200.0).collect();
        let right = left.iter().map(|s| s / 2.0).collect();
        Planar::from_channels(vec![left, right]).unwrap()
    }

    fn frames(audio: &Planar, piece: usize) -> Vec<Frame> {
        let mut framer = Framer::new();
        let mut out = Vec::new();
        for start in (0..audio.frames()).step_by(piece) {
            let end = audio.frames().min(start + piece);
            let part = (0..2)
                .map(|c| audio.channel(c).unwrap()[start..end].to_vec())
                .collect();
            out.extend(framer.push(&Planar::from_channels(part).unwrap()).unwrap());
        }
        out.extend(framer.finish());
        out
    }

    #[test]
    fn constants_match_the_model() {
        assert_eq!(STRIDE, SEGMENT * 99 / 100);
        assert_eq!(SEGMENT, usize::try_from(SAMPLE_RATE).unwrap());
    }

    #[test]
    fn a_frame_starts_at_every_stride() {
        for length in [0, 1, STRIDE, SEGMENT, SEGMENT + 1, 2 * SEGMENT + 7] {
            let made = frames(&signal(length), 1 + length / 3);
            let expected: Vec<(usize, usize)> = (0..length)
                .step_by(STRIDE)
                .map(|o| (o, SEGMENT.min(length - o)))
                .collect();
            let got: Vec<(usize, usize)> = made
                .iter()
                .map(|f| (f.offset, f.samples.frames()))
                .collect();
            assert_eq!(got, expected, "length {length}");
        }
    }

    #[test]
    fn pieces_do_not_change_the_frames() {
        let audio = signal(2 * SEGMENT + 7);
        assert_eq!(frames(&audio, audio.frames()), frames(&audio, 13));
    }

    #[test]
    fn the_scale_is_the_loudness_of_the_mono_mix() {
        let make = |l: f32, r: f32| {
            let audio = Planar::from_channels(vec![vec![l; 10], vec![r; 10]]).unwrap();
            frames(&audio, 10).remove(0)
        };
        let loud = make(0.75, 0.25);
        assert!((loud.scale - 0.5).abs() < 1e-6);
        assert!((loud.samples.channel(0).unwrap()[0] - 1.5).abs() < 1e-5);
        assert!(make(0.5, -0.5).scale < 1e-7);
        assert!(make(0.0, 0.0).scale < 1e-7);
        assert!(make(f32::MAX, f32::MAX).scale.is_finite());
    }

    #[test]
    fn overlap_add_restores_the_signal() {
        let audio = signal(2 * SEGMENT + 7);
        let out = overlap_add(&frames(&audio, 1000)).unwrap();
        assert_eq!(out.frames(), audio.frames());
        for channel in 0..2 {
            let pairs = out.channel(channel).unwrap().iter();
            assert!(
                pairs
                    .zip(audio.channel(channel).unwrap())
                    .all(|(a, b)| (a - b).abs() < 1e-5)
            );
        }
    }

    #[test]
    fn overlaps_are_blended_by_distance_from_the_edges() {
        let frame = |offset, value: f32| Frame {
            offset,
            scale: 2.0,
            samples: Planar::from_channels(vec![vec![value; SEGMENT]; 2]).unwrap(),
        };
        let out = overlap_add(&[frame(0, 1.0), frame(STRIDE, 3.0)]).unwrap();
        // First overlapping sample: weights are the overlap length and 1.
        let overlap = to_f32(SEGMENT - STRIDE);
        let expected = 2.0 * (overlap + 3.0) / (overlap + 1.0);
        assert!((out.channel(0).unwrap()[STRIDE] - expected).abs() < 1e-5);
    }

    #[test]
    fn bad_input_is_an_error() {
        let mono = Planar::from_channels(vec![vec![0.0]]).unwrap();
        assert_eq!(Framer::new().push(&mono), Err(AudioError::Channels(1)));
        let mut framer = Framer::new();
        framer.max_samples = 1;
        assert_eq!(framer.push(&signal(2)), Err(AudioError::TooLong));
        let frame = |offset| Frame {
            offset,
            scale: 1.0,
            samples: signal(5),
        };
        assert_eq!(overlap_add(&[frame(1)]), Err(AudioError::Frames));
        assert_eq!(
            overlap_add(&[frame(0), frame(STRIDE)]),
            Err(AudioError::Frames)
        );
        assert_eq!(
            overlap_add(&[Frame {
                scale: f32::NAN,
                ..frame(0)
            }]),
            Err(AudioError::NonFinite)
        );
        let full = Frame {
            samples: signal(SEGMENT),
            ..frame(0)
        };
        let stub = Frame {
            samples: signal(1),
            ..frame(STRIDE)
        };
        assert_eq!(overlap_add(&[full, stub]), Err(AudioError::Frames));
        assert_eq!(overlap_add(&[]).unwrap().frames(), 0);
    }
}
