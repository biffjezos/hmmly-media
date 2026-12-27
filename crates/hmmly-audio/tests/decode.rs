//! Decoding real files, whole, cut short and damaged.
#![cfg(feature = "decode")]

use hmmly_audio::decode::{DecodeError, Decoder, VideoTrack, video_track};

const FILES: [(&str, &[u8]); 4] = [
    ("wav", include_bytes!("data/tone.wav")),
    ("flac", include_bytes!("data/tone.flac")),
    ("mp3", include_bytes!("data/tone.mp3")),
    ("ogg", include_bytes!("data/tone.ogg")),
];

/// The same tone as AAC: in MP4, in MP4 behind a video track, and on its own.
const AAC: [(&str, &[u8]); 3] = [
    ("m4a", include_bytes!("data/tone.m4a")),
    ("mp4", include_bytes!("data/tone.mp4")),
    ("aac", include_bytes!("data/tone.aac")),
];

/// Damaged copies tried per format.
const ROUNDS: usize = 2_000;

/// 0.2 s of audio at 44.1 kHz.
const FRAMES: usize = 8_820;

fn decode(bytes: Vec<u8>) -> Result<Vec<f32>, DecodeError> {
    let mut decoder = Decoder::from_reader(std::io::Cursor::new(bytes), None)?;
    assert!((1..=2).contains(&decoder.channels()));
    let mut all = Vec::new();
    while let Some(chunk) = decoder.next_chunk()? {
        all.extend(chunk);
    }
    Ok(all)
}

#[test]
fn every_format_decodes_to_the_whole_tone() {
    for (name, bytes) in FILES {
        let samples = decode(bytes.to_vec()).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(samples.len(), FRAMES * 2, "{name}");
        let peak = samples.iter().fold(0.0_f32, |p, s| p.max(s.abs()));
        assert!((0.05..0.2).contains(&peak), "{name}: peak {peak}");
    }
}

#[test]
fn aac_decodes_to_the_tone_and_its_padding() {
    for (name, bytes) in AAC {
        let samples = decode(bytes.to_vec()).unwrap_or_else(|e| panic!("{name}: {e}"));
        // Whole blocks of 1024 frames around the audio.
        let frames = samples.len() / 2;
        assert_eq!(samples.len() % (1024 * 2), 0, "{name}");
        assert!(
            (FRAMES..FRAMES + 4096).contains(&frames),
            "{name}: {frames}"
        );
        let peak = samples.iter().fold(0.0_f32, |p, s| p.max(s.abs()));
        assert!((0.05..0.2).contains(&peak), "{name}: peak {peak}");
    }
}

#[test]
fn what_is_not_read_is_named() {
    let refused: [(&str, &[u8], &str); 4] = [
        // Says that it is HE-AAC.
        ("he", include_bytes!("data/he.m4a"), "HE-AAC"),
        ("ogg", include_bytes!("data/opus.ogg"), "Opus"),
        ("mp4", include_bytes!("data/opus.mp4"), "Opus"),
        ("webm", include_bytes!("data/opus.webm"), "WebM"),
    ];
    for (name, bytes, named) in refused {
        let error = decode(bytes.to_vec()).unwrap_err().to_string();
        assert!(error.contains(named), "{name}: {error}");
    }
}

/// AAC at 22.05 kHz may be HE-AAC that does not say so: it is read, and the
/// caller is told.
#[test]
fn low_rate_aac_is_read_and_marked() {
    let open = |bytes: &[u8]| Decoder::from_reader(std::io::Cursor::new(bytes.to_vec()), None);
    let low = include_bytes!("data/low.m4a");
    let decoder = open(low).unwrap();
    assert!(decoder.may_be_he_aac());
    assert_eq!(decoder.sample_rate(), 22_050);
    assert!(!decode(low.to_vec()).unwrap().is_empty());
    for (name, bytes) in AAC.into_iter().chain(FILES) {
        assert!(!open(bytes).unwrap().may_be_he_aac(), "{name}");
    }
}

fn has_video(bytes: &[u8]) -> VideoTrack {
    video_track(std::io::Cursor::new(bytes.to_vec()))
}

#[test]
fn audio_files_have_no_video_track() {
    let more: [&[u8]; 4] = [
        include_bytes!("data/low.m4a"),
        include_bytes!("data/he.m4a"),
        include_bytes!("data/opus.ogg"),
        include_bytes!("data/opus.mp4"),
    ];
    for bytes in FILES.into_iter().chain(AAC).map(|f| f.1).chain(more) {
        let expected = if bytes == AAC[1].1 {
            VideoTrack::Yes
        } else {
            VideoTrack::No
        };
        assert_eq!(has_video(bytes), expected, "{:?}", &bytes[..12]);
    }
}

#[test]
fn a_video_is_never_taken_for_audio() {
    // The index is at the end of the file, and the video codec has no decoder.
    let late = include_bytes!("data/video-late-index.mp4");
    assert_eq!(has_video(late), VideoTrack::Yes);
    for bytes in [
        &include_bytes!("data/video-unknown.mp4")[..],
        include_bytes!("data/video.ogv"),
        include_bytes!("data/video.webm"),
        include_bytes!("data/video.avi"),
        include_bytes!("data/video.mpg"),
        include_bytes!("data/video.ts"),
        include_bytes!("data/opus.webm"),
        &late[..late.len() / 2],
        b"",
        b"not a file of any kind",
    ] {
        assert_eq!(
            has_video(bytes),
            VideoTrack::Unknown,
            "{:?}",
            &bytes[..bytes.len().min(12)]
        );
    }
}

#[test]
fn damaged_videos_never_say_no_by_panicking() {
    let bytes = include_bytes!("data/tone.mp4");
    for at in 0..bytes.len() {
        let mut damaged = bytes.to_vec();
        damaged[at] ^= 0x55;
        let _ = has_video(&damaged);
    }
}

#[test]
fn a_file_cut_in_half_is_an_error() {
    // A bare AAC stream does not say how long it is.
    for (name, bytes) in FILES.into_iter().chain([AAC[0], AAC[1]]) {
        let cut = bytes[..bytes.len() / 2].to_vec();
        assert!(decode(cut).is_err(), "{name}");
    }
}

#[test]
fn damaged_bytes_never_panic() {
    let mut state = 0x2545_f491_u32;
    let mut next = |below: usize| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        usize::try_from(state).unwrap() % below
    };
    for (_, bytes) in FILES.into_iter().chain(AAC) {
        for round in 0..ROUNDS {
            let mut damaged = bytes.to_vec();
            // Half the rounds hit the headers.
            let span = if round % 2 == 0 { 128 } else { damaged.len() };
            for _ in 0..=next(8) {
                let at = next(span.min(damaged.len()));
                damaged[at] = u8::try_from(next(256)).unwrap();
            }
            let _ = decode(damaged);
        }
    }
}

#[test]
fn other_content_is_unsupported() {
    for bytes in [Vec::new(), b"not audio at all".repeat(100)] {
        assert!(matches!(decode(bytes), Err(DecodeError::Unsupported)));
    }
}

#[test]
fn a_missing_file_is_an_io_error() {
    assert!(matches!(
        Decoder::open("no/such/file.wav"),
        Err(DecodeError::Io(_))
    ));
}
