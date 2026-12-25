//! Averaging channels.

use crate::filter::to_f32;

/// The mean of sample `index` over `channels`, which all have it.
pub(crate) fn mean<'a>(
    channels: impl ExactSizeIterator<Item = &'a &'a [f32]>,
    index: usize,
) -> f32 {
    let count = to_f32(u32::try_from(channels.len()).unwrap_or(u32::MAX));
    channels.fold(0.0, |sum, channel| sum + channel[index] / count)
}
