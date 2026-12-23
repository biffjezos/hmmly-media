use crate::AudioError;

/// Planar `f32` audio: one equally long buffer per channel, one or two
/// channels.
#[derive(Clone, Debug, PartialEq)]
pub struct Planar {
    channels: Vec<Vec<f32>>,
}

impl Planar {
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
