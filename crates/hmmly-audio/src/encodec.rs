//! Framing for the `EnCodec` 48 kHz model: one-second stereo segments with 1%
//! overlap, each divided by its loudness.

use crate::{AudioError, MAX_DURATION_SECONDS, Planar, Resampler};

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

/// Turns a mono or stereo stream of any accepted rate into the model's input:
/// stereo at [`SAMPLE_RATE`]. The result does not depend on how the input is cut
/// into pieces.
#[derive(Debug)]
pub struct InputConverter {
    resampler: Resampler,
}

impl InputConverter {
    /// A converter for `channels` interleaved channels at `source_rate` Hz.
    ///
    /// # Errors
    ///
    /// [`AudioError::SampleRate`] or [`AudioError::Channels`].
    pub fn new(source_rate: u32, channels: usize) -> Result<Self, AudioError> {
        Ok(Self {
            resampler: Resampler::new(source_rate, SAMPLE_RATE, channels)?,
        })
    }

    /// Take the next piece of interleaved audio and return the output that is
    /// ready. A rejected piece leaves the converter unchanged.
    ///
    /// # Errors
    ///
    /// Those of [`Resampler::push_interleaved`].
    pub fn push_interleaved(&mut self, samples: &[f32]) -> Result<Planar, AudioError> {
        self.resampler.push_interleaved(samples)?.into_stereo()
    }

    /// End the stream and return the remaining output.
    ///
    /// # Errors
    ///
    /// Those of [`Planar::into_stereo`].
    pub fn finish(self) -> Result<Planar, AudioError> {
        self.resampler.finish().into_stereo()
    }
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
    let mut blender = Blender::new(width);
    let mut out = [Vec::with_capacity(total), Vec::with_capacity(total)];
    for (index, frame) in frames.iter().enumerate() {
        blender.add(&frame.samples, frame.scale);
        // Nothing before the next frame's start can change any more.
        let done = if index + 1 == frames.len() {
            usize::MAX
        } else {
            STRIDE
        };
        for (all, part) in out.iter_mut().zip(blender.take(done)?) {
            all.extend(part);
        }
    }
    Ok(Planar::from_valid(out.into()))
}

/// The weighted sum of overlapping frames, from the start of the next output.
#[derive(Debug)]
struct Blender {
    weights: Vec<f32>,
    out: [Vec<f32>; 2],
    sum: Vec<f32>,
}

impl Blender {
    /// For frames of at most `width` samples, `width` being the first one's.
    fn new(width: usize) -> Self {
        // Triangle over the first frame's length, never zero at its ends.
        let span = to_f32(width + 1);
        Self {
            weights: (0..width)
                .map(|i| 0.5 - (to_f32(i + 1) / span - 0.5).abs())
                .collect(),
            out: [Vec::new(), Vec::new()],
            sum: Vec::new(),
        }
    }

    /// Add a stereo frame that starts where the pending output starts.
    fn add(&mut self, samples: &Planar, scale: f32) {
        let length = self.sum.len().max(samples.frames());
        self.sum.resize(length, 0.0);
        for (channel, target) in self.out.iter_mut().enumerate() {
            target.resize(length, 0.0);
            let source = samples.channel(channel).unwrap_or_default();
            for ((o, &s), &w) in target.iter_mut().zip(source).zip(&self.weights) {
                *o += w * s * scale;
            }
        }
        for (total, &w) in self.sum[..samples.frames()].iter_mut().zip(&self.weights) {
            *total += w;
        }
    }

    /// Remove and return up to `count` finished samples of each channel.
    fn take(&mut self, count: usize) -> Result<[Vec<f32>; 2], AudioError> {
        let count = count.min(self.sum.len());
        let weights: Vec<f32> = self.sum.drain(..count).collect();
        let mut taken = [Vec::new(), Vec::new()];
        for (channel, target) in self.out.iter_mut().zip(&mut taken) {
            target.extend(channel.drain(..count).zip(&weights).map(|(s, &w)| s / w));
            if !target.iter().all(|s| s.is_finite()) {
                return Err(AudioError::NonFinite);
            }
        }
        Ok(taken)
    }
}

/// [`overlap_add`] for decoded segments that arrive one at a time, all with one
/// scale: [`STRIDE`] samples apart and [`SEGMENT`] long, except that the last
/// may be shorter.
#[derive(Debug)]
pub struct Joiner {
    scale: f32,
    /// Made for the first segment's length.
    blender: Option<Blender>,
    segments: usize,
    /// A shorter segment has been pushed.
    ended: bool,
}

impl Joiner {
    /// A joiner that multiplies every segment by `scale`.
    ///
    /// # Errors
    ///
    /// [`AudioError::NonFinite`] unless `scale` is finite.
    pub fn new(scale: f32) -> Result<Self, AudioError> {
        if !scale.is_finite() {
            return Err(AudioError::NonFinite);
        }
        Ok(Self {
            scale,
            blender: None,
            segments: 0,
            ended: false,
        })
    }

    /// Take the next decoded stereo segment and return the samples that no
    /// later segment changes: [`STRIDE`] of them, or a shorter last segment's
    /// up to that many. A rejected segment leaves the joiner unchanged.
    ///
    /// # Errors
    ///
    /// [`AudioError::Channels`] unless the segment is stereo;
    /// [`AudioError::Frames`] if it is empty or longer than [`SEGMENT`],
    /// follows a shorter one, or ends before the segment before it;
    /// [`AudioError::TooLong`] or [`AudioError::NonFinite`].
    pub fn push(&mut self, segment: &Planar) -> Result<Planar, AudioError> {
        if segment.channel_count() != 2 {
            return Err(AudioError::Channels(segment.channel_count()));
        }
        let length = segment.frames();
        let shortest = if self.segments == 0 {
            1
        } else {
            SEGMENT - STRIDE
        };
        if self.ended || length < shortest || length > SEGMENT {
            return Err(AudioError::Frames);
        }
        if self.segments >= Framer::new().max_samples.div_ceil(STRIDE) {
            return Err(AudioError::TooLong);
        }
        let scale = self.scale;
        let finite = |c| {
            let channel = segment.channel(c).unwrap_or_default();
            channel.iter().all(|s| (s * scale).is_finite())
        };
        if !(0..2).all(finite) {
            return Err(AudioError::NonFinite);
        }
        let blender = self.blender.get_or_insert_with(|| Blender::new(length));
        blender.add(segment, scale);
        let done = blender.take(STRIDE)?;
        self.segments += 1;
        self.ended = length < SEGMENT;
        Ok(Planar::from_valid(done.into()))
    }

    /// End the stream and return the rest.
    ///
    /// # Errors
    ///
    /// [`AudioError::NonFinite`].
    pub fn finish(self) -> Result<Planar, AudioError> {
        let rest = match self.blender {
            Some(mut blender) => blender.take(usize::MAX)?,
            None => [Vec::new(), Vec::new()],
        };
        Ok(Planar::from_valid(rest.into()))
    }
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

    fn segment(length: usize, seed: usize) -> Planar {
        let channel = |step: usize| {
            (0..length)
                .map(|i| to_f32((i * step + seed) % 199) / 100.0 - 1.0)
                .collect()
        };
        Planar::from_channels(vec![channel(3), channel(7)]).unwrap()
    }

    #[test]
    fn joined_pieces_equal_overlap_add() {
        let cases: [&[usize]; 6] = [
            &[1],
            &[500],
            &[SEGMENT],
            &[SEGMENT, SEGMENT, SEGMENT],
            &[SEGMENT, SEGMENT, SEGMENT - STRIDE],
            &[SEGMENT, SEGMENT, STRIDE + 7],
        ];
        for lengths in cases {
            let frames: Vec<Frame> = lengths
                .iter()
                .enumerate()
                .map(|(i, &length)| Frame {
                    offset: i * STRIDE,
                    scale: 0.7,
                    samples: segment(length, i),
                })
                .collect();
            let whole = overlap_add(&frames).unwrap();
            let mut joiner = Joiner::new(0.7).unwrap();
            let mut parts = [Vec::new(), Vec::new()];
            let mut append = |part: Planar| {
                for (c, all) in parts.iter_mut().enumerate() {
                    all.extend_from_slice(part.channel(c).unwrap());
                }
            };
            for (i, frame) in frames.iter().enumerate() {
                let done = joiner.push(&frame.samples).unwrap();
                assert_eq!(done.frames(), lengths[i].min(STRIDE), "{lengths:?}");
                append(done);
            }
            append(joiner.finish().unwrap());
            assert_eq!(Planar::from_channels(parts.into()).unwrap(), whole);
        }
    }

    #[test]
    fn the_joiner_refuses_bad_segments_and_stays_usable() {
        assert!(matches!(
            Joiner::new(f32::INFINITY),
            Err(AudioError::NonFinite)
        ));
        let mut joiner = Joiner::new(f32::MAX).unwrap();
        let loud = Planar::from_channels(vec![vec![2.0; 8]; 2]).unwrap();
        assert_eq!(joiner.push(&loud), Err(AudioError::NonFinite));
        let mut joiner = Joiner::new(1.0).unwrap();
        let mono = Planar::from_channels(vec![vec![0.0]]).unwrap();
        assert_eq!(joiner.push(&mono), Err(AudioError::Channels(1)));
        for length in [0, SEGMENT + 1] {
            assert_eq!(joiner.push(&segment(length, 0)), Err(AudioError::Frames));
        }
        joiner.push(&segment(SEGMENT, 0)).unwrap();
        let stub = segment(SEGMENT - STRIDE - 1, 0);
        assert_eq!(joiner.push(&stub), Err(AudioError::Frames));
        joiner.push(&segment(STRIDE, 0)).unwrap();
        assert_eq!(joiner.push(&segment(SEGMENT, 0)), Err(AudioError::Frames));
        assert_eq!(Joiner::new(1.0).unwrap().finish().unwrap().frames(), 0);
    }

    #[test]
    fn converted_input_does_not_depend_on_the_pieces() {
        for (rate, channels) in [(44_100, 1), (44_100, 2), (48_000, 1), (16_000, 2)] {
            let input: Vec<f32> = (0..20_000 * channels)
                .map(|i| to_f32(i % 137) / 150.0 - 0.4)
                .collect();
            // What the app did: the resampler in blocks of 4096 frames, then
            // stereo.
            let mut resampler = Resampler::new(rate, SAMPLE_RATE, channels).unwrap();
            let mut expected: Vec<Planar> = input
                .chunks(4096 * channels)
                .map(|c| {
                    resampler
                        .push_interleaved(c)
                        .unwrap()
                        .into_stereo()
                        .unwrap()
                })
                .collect();
            expected.push(resampler.finish().into_stereo().unwrap());
            for piece in [1, 333, 20_000] {
                let mut converter = InputConverter::new(rate, channels).unwrap();
                let mut got: Vec<Planar> = input
                    .chunks(piece * channels)
                    .map(|c| converter.push_interleaved(c).unwrap())
                    .collect();
                got.push(converter.finish().unwrap());
                for channel in 0..2 {
                    let all = |parts: &[Planar]| -> Vec<f32> {
                        parts
                            .iter()
                            .flat_map(|p| p.channel(channel).unwrap().to_vec())
                            .collect()
                    };
                    assert_eq!(all(&got), all(&expected), "{rate} {channels} {piece}");
                }
            }
        }
        assert!(matches!(
            InputConverter::new(4_000, 1),
            Err(AudioError::SampleRate(4_000))
        ));
    }
}
