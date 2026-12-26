//! Training chunks: the frames of one recording in pieces, each with the
//! targets for predicting the next frame.

use crate::{CODEBOOKS, Frame, TokenError, TokenFile};

/// Frames in a chunk; the last one of a recording may have fewer.
pub const FRAMES_PER_CHUNK: usize = 300;

/// The caller's model's ids for what is not audio.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecialTokens {
    /// Starts every chunk's input.
    pub bos: u16,
    /// The target after a chunk's last frame.
    pub eos: u16,
    /// For filling a batch; chunks contain none.
    pub pad: u16,
    /// Every id the model knows is below this.
    pub vocabulary_size: u32,
}

/// One chunk. `input_ids`, `labels` and the masks have `frame_count + 1`
/// entries.
#[derive(Clone, Debug, PartialEq)]
pub struct Chunk {
    /// Its number within the recording, from 0.
    pub index: u64,
    /// Its first frame within the recording.
    pub start_frame: u64,
    /// Its audio frames.
    pub frame_count: usize,
    /// BOS, then the frames.
    pub input_ids: Vec<Frame>,
    /// The frames, then EOS.
    pub labels: Vec<Frame>,
    /// 1 where the label is an audio frame, 0 for the end.
    pub loss_mask: Vec<u8>,
    /// All 1.
    pub attention_mask: Vec<u8>,
    /// Where each segment that reaches into the chunk starts within it.
    pub segment_boundaries: Vec<u32>,
    /// The same starts within the recording.
    pub segment_start_frames: Vec<u64>,
    /// The frames of each of those segments.
    pub segment_frame_counts: Vec<u32>,
    /// The scale of each of those segments.
    pub segment_scales: Vec<f64>,
    /// Whether the recording ends with this chunk.
    pub is_final: bool,
}

/// Cut a recording into chunks. Chunks never reach into another recording.
///
/// # Errors
///
/// [`TokenError::Tokens`] unless the three ids differ and are all outside the
/// codebook and below the vocabulary size, and the errors of [`TokenFile::write`] for invalid contents.
pub fn chunks(file: &TokenFile, tokens: SpecialTokens) -> Result<Vec<Chunk>, TokenError> {
    let SpecialTokens {
        bos,
        eos,
        pad,
        vocabulary_size,
    } = tokens;
    if [bos, eos, pad]
        .iter()
        .any(|&id| id < crate::CODEBOOK_SIZE || u32::from(id) >= vocabulary_size)
        || bos == eos
        || bos == pad
        || eos == pad
    {
        return Err(TokenError::Tokens);
    }
    let total = file.frame_count()?;
    let mut flat = Vec::with_capacity(total);
    // `(start, length, scale)` of every segment.
    let mut spans = Vec::with_capacity(file.segments.len());
    for segment in &file.segments {
        spans.push((flat.len(), segment.frames.len(), segment.scale));
        flat.extend_from_slice(&segment.frames);
    }
    // A position above `u32::MAX` is more audio than any file holds.
    let narrow = |n: usize| u32::try_from(n).map_err(|_| TokenError::TooLarge);
    let mut out = Vec::with_capacity(total.div_ceil(FRAMES_PER_CHUNK));
    // The first span that can still reach into a chunk.
    let mut first = 0;
    for (index, frames) in flat.chunks(FRAMES_PER_CHUNK).enumerate() {
        let start = index * FRAMES_PER_CHUNK;
        let end = start + frames.len();
        while spans
            .get(first)
            .is_some_and(|&(at, len, _)| at + len <= start)
        {
            first += 1;
        }
        let mut chunk = Chunk {
            index: index as u64,
            start_frame: start as u64,
            frame_count: frames.len(),
            input_ids: Vec::with_capacity(frames.len() + 1),
            labels: Vec::with_capacity(frames.len() + 1),
            loss_mask: vec![1; frames.len()],
            attention_mask: vec![1; frames.len() + 1],
            segment_boundaries: Vec::new(),
            segment_start_frames: Vec::new(),
            segment_frame_counts: Vec::new(),
            segment_scales: Vec::new(),
            is_final: end == total,
        };
        chunk.input_ids.push([bos; CODEBOOKS]);
        chunk.input_ids.extend_from_slice(frames);
        chunk.labels.extend_from_slice(frames);
        chunk.labels.push([eos; CODEBOOKS]);
        chunk.loss_mask.push(0);
        for &(at, len, scale) in spans[first..].iter().take_while(|s| s.0 < end) {
            chunk
                .segment_boundaries
                .push(narrow(at.saturating_sub(start))?);
            chunk.segment_start_frames.push(at as u64);
            chunk.segment_frame_counts.push(narrow(len)?);
            chunk.segment_scales.push(scale);
        }
        out.push(chunk);
    }
    Ok(out)
}
