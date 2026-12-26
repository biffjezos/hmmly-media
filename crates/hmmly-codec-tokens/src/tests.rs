use super::*;

/// Printed by the writer this one replaces, for [`sample`].
const GOLDEN_HEADER: &str = concat!(
    r#"{"bandwidth_kbps":6.0,"channels":2,"codebook_count":4,"codebook_size":1024,"#,
    r#""codec_id":"facebook/encodec_48khz","codec_package":"hmmly-ml","format_version":1,"#,
    r#""frame_rate":150,"normalization":"per-segment-rms-scale","original_sample_count":48100,"#,
    r#""overlap_fraction":0.009999999776482582,"sample_rate":48000,"segment_seconds":1.0,"#,
    r#""segments":[{"frame_count":2,"scale":0.5},{"frame_count":1,"scale":0.1234000027179718}],"#,
    r#""token_frame_count":3}"#,
);

fn sample() -> TokenFile {
    TokenFile {
        sample_count: 48_100,
        segments: vec![
            Segment {
                scale: 0.5,
                frames: vec![[1, 2, 3, 4], [5, 6, 7, 1023]],
            },
            Segment {
                scale: f64::from(0.1234_f32),
                frames: vec![[9, 10, 11, 12]],
            },
        ],
    }
}

fn bytes_of(header: &str, ids: &[u16]) -> Vec<u8> {
    let mut bytes = b"FSCODEC1".to_vec();
    bytes.extend(u32::try_from(header.len()).unwrap().to_le_bytes());
    bytes.extend(header.as_bytes());
    bytes.extend(ids.iter().flat_map(|id| id.to_le_bytes()));
    bytes
}

/// Each segment codebook by codebook.
const PAYLOAD: [u16; 12] = [1, 5, 2, 6, 3, 7, 4, 1023, 9, 10, 11, 12];

fn read(bytes: &[u8]) -> Result<TokenFile, TokenError> {
    TokenFile::read(bytes)
}

#[test]
fn the_bytes_are_those_of_the_writer_it_replaces() {
    let expected = bytes_of(GOLDEN_HEADER, &PAYLOAD);
    let mut written = Vec::new();
    sample().write(&mut written).unwrap();
    assert_eq!(written, expected);
    assert_eq!(read(&expected).unwrap(), sample());
}

#[test]
fn damaged_files_are_refused() {
    let good = bytes_of(GOLDEN_HEADER, &PAYLOAD);
    for length in 0..good.len() {
        assert!(read(&good[..length]).is_err(), "cut to {length}");
    }
    let mut long = good.clone();
    long.push(0);
    assert!(matches!(read(&long), Err(TokenError::Trailing)));
    let mut magic = good.clone();
    magic[0] = b'X';
    assert!(matches!(read(&magic), Err(TokenError::Magic)));
    let with_length = |length: u32| {
        let mut bad = good.clone();
        bad[8..12].copy_from_slice(&length.to_le_bytes());
        read(&bad)
    };
    assert!(matches!(with_length(0), Err(TokenError::HeaderLength)));
    // A length the file does not have is an early end, and allocates nothing
    // ahead.
    assert!(matches!(with_length(u32::MAX), Err(TokenError::Io(_))));
    let mut ids = PAYLOAD;
    ids[3] = CODEBOOK_SIZE;
    assert!(matches!(
        read(&bytes_of(GOLDEN_HEADER, &ids)),
        Err(TokenError::Code)
    ));
}

#[test]
fn headers_that_break_the_contract_are_refused() {
    let with = |from: &str, to: &str| {
        assert!(GOLDEN_HEADER.contains(from), "{from}");
        read(&bytes_of(&GOLDEN_HEADER.replace(from, to), &PAYLOAD))
    };
    for (from, to) in [
        ("\"format_version\":1", "\"format_version\":2"),
        ("hmmly-ml", "other"),
        ("0.009999999776482582", "0.02"),
        ("\"bandwidth_kbps\":6.0", "\"bandwidth_kbps\":12.0"),
        ("\"sample_rate\":48000", "\"sample_rate\":44100"),
    ] {
        assert!(matches!(with(from, to), Err(TokenError::Contract)), "{to}");
    }
    for (from, to) in [
        ("\"token_frame_count\":3", "\"token_frame_count\":4"),
        ("\"frame_count\":1", "\"frame_count\":0"),
        ("\"scale\":0.5", "\"scale\":-0.5"),
        ("48100", "0"),
    ] {
        assert!(matches!(with(from, to), Err(TokenError::Segments)), "{to}");
    }
    let huge = "\"frame_count\":18446744073709551615";
    assert!(matches!(
        with("\"frame_count\":1", huge),
        Err(TokenError::TooLarge)
    ));
    assert!(matches!(
        with("\"channels\":2", "\"channels\":2,\"more\":1"),
        Err(TokenError::Header(_))
    ));
}

#[test]
fn invalid_contents_are_not_written() {
    let refused = |change: fn(&mut TokenFile)| {
        let mut file = sample();
        change(&mut file);
        let mut out = Vec::new();
        assert!(file.write(&mut out).is_err());
        assert!(out.is_empty());
    };
    refused(|f| f.segments.clear());
    refused(|f| f.sample_count = 0);
    refused(|f| f.segments[0].frames.clear());
    refused(|f| f.segments[0].scale = f64::NAN);
    refused(|f| f.segments[1].frames[0][2] = CODEBOOK_SIZE);
}

const TOKENS: SpecialTokens = SpecialTokens {
    bos: 1024,
    eos: 1025,
    pad: 1026,
    vocabulary_size: 1027,
};

#[test]
fn chunks_cover_the_recording_and_name_their_segments() {
    let segment = |length: usize, scale: f64| Segment {
        scale,
        frames: (0..length)
            .map(|i| [u16::try_from(i % 1024).unwrap(); 4])
            .collect(),
    };
    let file = TokenFile {
        sample_count: 1,
        segments: vec![segment(150, 1.0), segment(150, 2.0), segment(200, 3.0)],
    };
    let chunks = chunks(&file, TOKENS).unwrap();
    assert_eq!(chunks.len(), 2);
    let (one, two) = (&chunks[0], &chunks[1]);
    assert_eq!((one.frame_count, two.frame_count), (300, 200));
    assert_eq!((one.is_final, two.is_final), (false, true));
    assert_eq!((two.index, two.start_frame), (1, 300));
    assert_eq!(one.segment_boundaries, [0, 150]);
    assert_eq!(one.segment_scales, [1.0, 2.0]);
    assert_eq!(two.segment_boundaries, [0]);
    assert_eq!(two.segment_start_frames, [300]);
    assert_eq!(two.segment_frame_counts, [200]);
    assert_eq!(one.input_ids.len(), 301);
    assert_eq!(one.input_ids[0], [1024; 4]);
    assert_eq!(one.labels[300], [1025; 4]);
    assert_eq!(one.input_ids[1..], one.labels[..300]);
    assert_eq!((one.loss_mask[299], one.loss_mask[300]), (1, 0));
    assert_eq!(one.attention_mask, [1; 301]);
}

#[test]
fn a_segment_across_a_chunk_edge_is_in_both() {
    let mut file = sample();
    file.segments[0].frames = vec![[0; 4]; 299];
    file.segments[1].frames = vec![[0; 4]; 2];
    let chunks = chunks(&file, TOKENS).unwrap();
    assert_eq!(chunks[0].segment_boundaries, [0, 299]);
    assert_eq!(chunks[1].segment_boundaries, [0]);
    assert_eq!(chunks[1].segment_start_frames, [299]);
}

#[test]
fn special_tokens_must_be_distinct_and_outside_the_codebook() {
    for (bos, eos, pad) in [(5, 1025, 1026), (1024, 1024, 1026), (1024, 1025, 1024)] {
        let tokens = SpecialTokens {
            bos,
            eos,
            pad,
            ..TOKENS
        };
        assert!(matches!(chunks(&sample(), tokens), Err(TokenError::Tokens)));
    }
    let small = SpecialTokens {
        vocabulary_size: 1026,
        ..TOKENS
    };
    assert!(matches!(chunks(&sample(), small), Err(TokenError::Tokens)));
}

#[test]
fn a_recording_of_many_hours_is_one_file() {
    // Twelve hours: 150 frames and one segment per second.
    let segment = Segment {
        scale: 0.5,
        frames: vec![[1; 4]; 150],
    };
    let file = TokenFile {
        sample_count: 12 * 3600 * 48_000,
        segments: vec![segment; 12 * 3600],
    };
    let mut bytes = Vec::new();
    file.write(&mut bytes).unwrap();
    assert_eq!(read(&bytes).unwrap(), file);
}
