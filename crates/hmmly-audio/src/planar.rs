use crate::{AudioError, MAX_CHANNELS};

/// Planar `f32` audio: one equally long buffer per channel, one or two
/// channels.
#[derive(Clone, Debug, PartialEq)]
pub struct Planar {
    channels: Vec<Vec<f32>>,
}

impl Planar {
    /// Audio from one or two equally long buffers of finite samples.
    ///
    /// # Errors
    ///
    /// [`AudioError::Channels`], [`AudioError::PartialFrame`] if the lengths
    /// differ, or [`AudioError::NonFinite`].
    pub fn from_channels(channels: Vec<Vec<f32>>) -> Result<Self, AudioError> {
        if !(1..=MAX_CHANNELS).contains(&channels.len()) {
            return Err(AudioError::Channels(channels.len()));
        }
        if channels.iter().any(|c| c.len() != channels[0].len()) {
            return Err(AudioError::PartialFrame);
        }
        if !channels.iter().flatten().all(|s| s.is_finite()) {
            return Err(AudioError::NonFinite);
        }
        Ok(Self { channels })
    }

    /// For buffers the crate itself built to the same rules.
    pub(crate) fn from_valid(channels: Vec<Vec<f32>>) -> Self {
        Self { channels }
    }

    pub(crate) fn empty(channels: usize) -> Self {
        Self {
            channels: vec![Vec::new(); channels],
        }
    }

    pub(crate) fn channel_mut(&mut self, index: usize) -> &mut Vec<f32> {
        &mut self.channels[index]
    }

    /// Number of channels.
    #[must_use]
    pub fn channel_count(&self) -> usize {
        self.channels.len()
    }

    /// Number of frames (samples per channel).
    #[must_use]
    pub fn frames(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    /// The samples of one channel, or `None` past the last one.
    #[must_use]
    pub fn channel(&self, index: usize) -> Option<&[f32]> {
        self.channels.get(index).map(Vec::as_slice)
    }

    /// Make the audio stereo: mono is duplicated, stereo is kept.
    ///
    /// # Errors
    ///
    /// [`AudioError::Channels`] if there is no channel.
    pub fn into_stereo(mut self) -> Result<Self, AudioError> {
        match self.channels.len() {
            1 => {
                let copy = self.channels[0].clone();
                self.channels.push(copy);
                Ok(self)
            }
            2 => Ok(self),
            count => Err(AudioError::Channels(count)),
        }
    }
}
