use std::fmt;

use crate::{MAX_CHANNELS, MAX_DURATION_SECONDS, MAX_SAMPLE_RATE, MIN_SAMPLE_RATE};

/// What can go wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioError {
    /// A sample rate outside [`MIN_SAMPLE_RATE`]`..=`[`MAX_SAMPLE_RATE`].
    SampleRate(u32),
    /// A channel count of zero or above [`MAX_CHANNELS`].
    Channels(usize),
    /// A chunk that does not end on a frame boundary.
    PartialFrame,
    /// A sample that is infinite or not a number.
    NonFinite,
    /// More than [`MAX_DURATION_SECONDS`] of input.
    TooLong,
    /// Frames that do not form one framed signal.
    Frames,
    /// Analysis parameters outside their limits.
    Parameters,
}

impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SampleRate(rate) => write!(
                f,
                "sample rate {rate} Hz is outside {MIN_SAMPLE_RATE} to {MAX_SAMPLE_RATE} Hz"
            ),
            Self::Channels(count) => {
                write!(f, "{count} channels; 1 to {MAX_CHANNELS} are supported")
            }
            Self::PartialFrame => write!(f, "the channels do not end together"),
            Self::Frames => write!(f, "the frames do not form one signal"),
            Self::Parameters => write!(f, "a parameter is outside its limits"),
            Self::NonFinite => write!(f, "a sample is infinite or not a number"),
            Self::TooLong => write!(f, "audio is longer than {MAX_DURATION_SECONDS} seconds"),
        }
    }
}

impl std::error::Error for AudioError {}
