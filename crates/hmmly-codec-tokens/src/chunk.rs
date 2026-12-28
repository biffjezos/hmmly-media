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

/// One chunk. `input_ids`, `labels` and the masks have `frame_count + 1` entries.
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

/// Cut a recording into the default 300-frame chunks.
pub fn chunks(file: &TokenFile, tokens: SpecialTokens) -> Result<Vec<Chunk>, TokenError> {
    chunks_with_size(file, tokens, FRAMES_PER_CHUNK)
}

/// Cut a recording into chunks of at most `chunk_frames`. Chunks never reach
/// into another recording, and a final partial chunk is retained.
///
/// # Errors
///
/// Returns `TokenError::Tokens` for invalid special token ids,
/// `TokenError::TooLarge` for unrepresentable metadata, and the errors of
/// `TokenFile::frame_count` for invalid token contents. A zero chunk size
/// returns `TokenError::Tokens`.
pub fn chunks_with_size(
    file: &TokenFile,
    tokens: SpecialTokens,
    chunk_frames: usize,
) -> Result<Vec<Chunk>, TokenError> {
    let SpecialTokens {\n        bos,\n        eos,\n        pad,\n        vocabulary_size,\n    } = tokens;
    if chunk_frames == 0
        || [bos, eos, pad]\n            .iter()\n            .any(|&id| id < crate::CODEBOOK_SIZE || u32::from(id) >= vocabulary_size)\n        || bos == eos\n        || bos == pad\n        || eos == pad
    {
        return Err(TokenError::Tokens);
    }
    let total = file.frame_count()?;
    let mut flat = Vec::with_capacity(total);
    // (start, length, scale) of every segment.
    let mut spans = Vec::with_capacity(file.segments.len());
    for segment in &file.segments {
        spans.push((flat.len(), segment.frames.len(), segment.scale));
        flat.extend_from_slice(&segment.frames);
    }
    let narrow = |n: usize| u32::try_from(n).map_err(|_| TokenError::TooLarge);
    let mut out = Vec::with_capacity(total.div_ceil(chunk_frames));
    let mut first = 0;
    for (index, frames) in flat.chunks(chunk_frames).enumerate() {
        let start = index\n            .checked_mul(chunk_frames)\n            .ok_or(TokenError::TooLarge)?;
        let end = start\n            .checked_add(frames.len())\n            .ok_or(TokenError::TooLarge)?;
        while spans\n            .get(first)\n            .is_some_and(|&(at, len, _)| at + len <= start)\n        {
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
            chunk\n                .segment_boundaries\n                .push(narrow(at.saturating_sub(start))?);
            chunk.segment_start_frames.push(at as u64);
            chunk.segment_frame_counts.push(narrow(len)?);
            chunk.segment_scales.push(scale);
        }
        out.push(chunk);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Segment;

    fn file() -> TokenFile {
        TokenFile {
            sample_count: 48_000,
            segments: vec![
                Segment {\n                    scale: 0.5,\n                    frames: vec![[1; CODEBOOKS]; 4],\n                },
                Segment {\n                    scale: 0.75,\n                    frames: vec![[2; CODEBOOKS]; 5],\n                },
            ],
        }
    }

    fn tokens() -> SpecialTokens {
        SpecialTokens {\n            bos: 1024,\n            eos: 1025,\n            pad: 1026,\n            vocabulary_size: 1027,\n        }
    }

    #[test]
    fn custom_size_keeps_final_partial_chunk_and_metadata() {
        let chunks = chunks_with_size(&file(), tokens(), 4).unwrap();
        assert_eq!(chunks.len(), 3);
        assert_eq!(\n            chunks.iter().map(|c| c.frame_count).collect::<Vec<_>>(),\n            [4, 4, 1]\n        );
        assert_eq!(\n            chunks.iter().map(|c| c.start_frame).collect::<Vec<_>>(),\n            [0, 4, 8]\n        );
        assert_eq!(chunks.iter().filter(|c| c.is_final).count(), 1);
        assert!(!chunks[0].is_final);
        assert!(!chunks[1].is_final);
        assert!(chunks[2].is_final);
        assert_eq!(chunks[1].segment_boundaries, [0]);
        assert_eq!(chunks[1].segment_start_frames, [4]);
        assert_eq!(chunks[1].segment_frame_counts, [5]);
        assert_eq!(chunks[1].segment_scales, [0.75]);
        for chunk in chunks {
            assert_eq!(chunk.input_ids.len(), chunk.frame_count + 1);
            assert_eq!(chunk.labels.len(), chunk.frame_count + 1);
            assert_eq!(chunk.loss_mask.len(), chunk.frame_count + 1);
            assert_eq!(chunk.attention_mask, vec![1; chunk.frame_count + 1]);
            assert_eq!(chunk.input_ids[0], [1024; CODEBOOKS]);
            assert_eq!(chunk.labels.last(), Some(&[1025; CODEBOOKS]));
            assert_eq!(chunk.loss_mask.last(), Some(&0));
        }
    }

    #[test]
    fn larger_size_returns_one_short_chunk() {
        let result = chunks_with_size(&file(), tokens(), 32).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].frame_count, 9);
        assert!(result[0].is_final);
        assert_eq!(result[0].segment_boundaries, [0, 4]);
    }

    #[test]
    fn default_wrapper_keeps_three_hundred_frame_contract() {
        let mut f = file();
        f.segments[0].frames = vec![[1; CODEBOOKS]; 301];
        f.segments[1].frames = vec![[2; CODEBOOKS]; 5];
        let result = chunks(&f, tokens()).unwrap();
        assert_eq!(\n            result.iter().map(|c| c.frame_count).collect::<Vec<_>>(),\n            [300, 6]\n        );
        assert!(result[1].is_final);
    }

    #[test]
    fn zero_size_and_invalid_special_tokens_are_rejected() {
        assert!(matches!(\n            chunks_with_size(&file(), tokens(), 0),\n            Err(TokenError::Tokens)\n        ));
        let mut bad = tokens();
        bad.pad = bad.bos;
        assert!(matches!(\n            chunks_with_size(&file(), bad, 4),\n            Err(TokenError::Tokens)\n        ));
    }
}
