//! The JSON header. The field order is the order of the bytes on disk.

use serde::{Deserialize, Serialize};

use crate::{CODEBOOK_SIZE, CODEBOOKS, MAX_FRAMES, TokenError, valid_scale};

const CODEC_ID: &str = "facebook/encodec_48khz";
const CODEC_PACKAGE: &str = "hmmly-ml";
const NORMALIZATION: &str = "per-segment-rms-scale";
const BANDWIDTH_KBPS: f32 = 6.0;
const SAMPLE_RATE: u32 = 48_000;
const CHANNELS: u16 = 2;
const FRAME_RATE: u32 = 150;
const FORMAT_VERSION: u32 = 1;
const SEGMENT_SECONDS: f32 = 1.0;
const OVERLAP_FRACTION: f32 = 0.01;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Header {
    // Numbers that are `f32` in the contract are stored widened to `f64`.
    bandwidth_kbps: f64,
    channels: u16,
    codebook_count: u64,
    codebook_size: u16,
    codec_id: String,
    codec_package: String,
    format_version: u32,
    frame_rate: u32,
    normalization: String,
    pub(crate) original_sample_count: u64,
    overlap_fraction: f64,
    sample_rate: u32,
    segment_seconds: f64,
    segments: Vec<HeaderSegment>,
    token_frame_count: u64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct HeaderSegment {
    pub(crate) frame_count: u64,
    pub(crate) scale: f64,
}

/// Whether `value` is the `f32` number `expected`, to `f32` precision.
fn is(value: f64, expected: f32) -> bool {
    (value - f64::from(expected)).abs() < f64::from(f32::EPSILON) * f64::from(expected) / 2.0
}

impl Header {
    pub(crate) fn new(sample_count: u64, segments: Vec<HeaderSegment>, frames: u64) -> Self {
        Self {
            bandwidth_kbps: f64::from(BANDWIDTH_KBPS),
            channels: CHANNELS,
            codebook_count: CODEBOOKS as u64,
            codebook_size: CODEBOOK_SIZE,
            codec_id: CODEC_ID.to_owned(),
            codec_package: CODEC_PACKAGE.to_owned(),
            format_version: FORMAT_VERSION,
            frame_rate: FRAME_RATE,
            normalization: NORMALIZATION.to_owned(),
            original_sample_count: sample_count,
            overlap_fraction: f64::from(OVERLAP_FRACTION),
            sample_rate: SAMPLE_RATE,
            segment_seconds: f64::from(SEGMENT_SECONDS),
            segments,
            token_frame_count: frames,
        }
    }

    /// The frame count and scale of every segment, once the header matches the
    /// contract and its counts add up.
    pub(crate) fn check(&self) -> Result<Vec<(usize, f64)>, TokenError> {
        if self.format_version != FORMAT_VERSION
            || self.codec_id != CODEC_ID
            || self.codec_package != CODEC_PACKAGE
            || self.sample_rate != SAMPLE_RATE
            || self.channels != CHANNELS
            || !is(self.bandwidth_kbps, BANDWIDTH_KBPS)
            || self.codebook_size != CODEBOOK_SIZE
            || self.codebook_count != CODEBOOKS as u64
            || self.frame_rate != FRAME_RATE
            || !is(self.segment_seconds, SEGMENT_SECONDS)
            || !is(self.overlap_fraction, OVERLAP_FRACTION)
            || self.normalization != NORMALIZATION
        {
            return Err(TokenError::Contract);
        }
        if self.original_sample_count == 0 || self.segments.is_empty() {
            return Err(TokenError::Segments);
        }
        let mut total = 0_usize;
        let mut counts = Vec::with_capacity(self.segments.len());
        for segment in &self.segments {
            if segment.frame_count == 0 || !valid_scale(segment.scale) {
                return Err(TokenError::Segments);
            }
            let count = usize::try_from(segment.frame_count).map_err(|_| TokenError::TooLarge)?;
            total = total
                .checked_add(count)
                .filter(|&t| t <= MAX_FRAMES)
                .ok_or(TokenError::TooLarge)?;
            counts.push((count, segment.scale));
        }
        if total as u64 != self.token_frame_count {
            return Err(TokenError::Segments);
        }
        Ok(counts)
    }
}
