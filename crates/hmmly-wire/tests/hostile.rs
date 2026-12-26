//! Input made to hurt, and the bytes the formats must keep.

use hmmly_wire::picture::{self, Kind, Mode};
use hmmly_wire::{pair, reply};
use miniz_oxide::deflate::compress_to_vec;

fn bytes(n: usize, step: usize) -> Vec<u8> {
    (0..n)
        .map(|i| u8::try_from(i * step % 251).unwrap())
        .collect()
}

fn sample_picture(mode: Mode) -> Vec<u8> {
    picture::encode(Kind::Seg, mode, 37, 23, &bytes(37 * 23 * 3, 31)).unwrap()
}

fn sample_reply() -> Vec<u8> {
    let depth = (0..25_u16).map(|i| i.wrapping_mul(9000)).collect();
    reply::encode(&reply::Reply {
        depth: Some((5, depth)),
        seg: Some((7, 3, bytes(21, 5))),
        ms_decode: 1.5,
        ms_depth: 2.0,
        ms_seg: 3.0,
    })
    .unwrap()
}

fn sample_pair() -> Vec<u8> {
    let (w, h) = (65, 66);
    pair::encode(
        true,
        (w, h),
        &bytes(w * h * 4, 7),
        &bytes(w * h, 3),
        &bytes(w * h * 4, 11),
    )
    .unwrap()
}

fn hash(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

/// Lengths and hashes of what the code this crate was moved from writes for the
/// same input: the other side may still run it.
#[test]
fn bytes_are_those_of_the_original() {
    for (name, data, len, expected) in [
        (
            "lossless",
            sample_picture(Mode::Lossless),
            220,
            0x632d_e925_e101_d33a_u64,
        ),
        (
            "sub420",
            sample_picture(Mode::Sub420),
            360,
            0x685d_df70_1f31_fca5_u64,
        ),
        ("reply", sample_reply(), 90, 0x7077_2d13_98c8_1a4e_u64),
        ("pair", sample_pair(), 1677, 0x7b3d_e0be_e671_4cd7_u64),
    ] {
        assert_eq!((data.len(), hash(&data)), (len, expected), "{name}");
    }
}

/// Every cut and many single-byte changes: an error or a value, never a panic.
fn damage(good: &[u8], try_it: impl Fn(&[u8])) {
    for end in 0..good.len() {
        try_it(&good[..end]);
    }
    for at in 0..good.len() {
        for value in [0x00, 0x01, 0x7F, 0x80, 0xFF, good[at] ^ 0x10] {
            let mut bad = good.to_vec();
            bad[at] = value;
            try_it(&bad);
        }
    }
}

#[test]
fn damaged_input_never_panics() {
    for mode in [Mode::Lossless, Mode::Sub420] {
        damage(&sample_picture(mode), |b| {
            let _ = picture::decode_all(b, 2);
        });
    }
    damage(&sample_reply(), |b| {
        let _ = reply::decode(b);
    });
    damage(&sample_pair(), |b| {
        let _ = pair::decode_all(b, 3);
    });
}

#[test]
fn cut_input_is_an_error() {
    let good = sample_reply();
    for end in 0..good.len() - 1 {
        assert!(reply::decode(&good[..end]).is_err(), "{end}");
    }
    let good = sample_pair();
    for end in 0..good.len() {
        assert!(pair::decode_one(&good[..end]).is_err(), "{end}");
    }
}

/// An answer header of these sides with `data` behind it.
fn answer(flags: u8, side: u16, w: u16, h: u16, data: &[u8]) -> Vec<u8> {
    let mut b = b"FSDR".to_vec();
    b.extend_from_slice(&[2, flags]);
    for n in [side, w, h] {
        b.extend_from_slice(&n.to_le_bytes());
    }
    b.extend_from_slice(&[0; 12]);
    b.extend_from_slice(&compress_to_vec(data, 3));
    b
}

#[test]
fn an_answer_cannot_claim_a_huge_map() {
    for b in [
        answer(1, u16::MAX, 0, 0, &[0]),
        answer(1, 4097, 0, 0, &[0]),
        answer(2, 0, u16::MAX, u16::MAX, &[0]),
        answer(3, 4096, 4097, 1, &[0]),
    ] {
        let error = reply::decode(&b).unwrap_err().to_string();
        assert!(error.contains("larger than"), "{error}");
    }
    let error = reply::decode(&answer(4, 0, 0, 0, &[])).unwrap_err();
    assert!(error.to_string().contains("flags"), "{error}");
    for side in [4097, usize::MAX] {
        let huge = reply::Reply {
            depth: Some((side, Vec::new())),
            ..reply::Reply::default()
        };
        assert!(reply::encode(&huge).is_err());
        let huge = reply::Reply {
            seg: Some((side, side, Vec::new())),
            ..reply::Reply::default()
        };
        assert!(reply::encode(&huge).is_err());
    }
}

#[test]
fn inflating_stops_at_what_the_header_allows() {
    // 64 MB of zeros in a few kilobytes, behind headers that allow little.
    let bomb = compress_to_vec(&vec![0; 64 << 20], 3);
    let mut b = answer(2, 0, 2, 2, &[]);
    b.truncate(24);
    b.extend_from_slice(&bomb);
    assert!(
        reply::decode(&b)
            .unwrap_err()
            .to_string()
            .contains("damaged")
    );
    let mut b = b"FSDP\x01\x00\x01\x08\x00\x08\x00".to_vec();
    b.extend_from_slice(&u32::try_from(bomb.len()).unwrap().to_le_bytes());
    b.extend_from_slice(&bomb);
    assert!(
        picture::decode_one(&b)
            .unwrap_err()
            .to_string()
            .contains("damaged")
    );
}

#[test]
fn the_number_of_parts_is_limited() {
    let body = sample_picture(Mode::Lossless).repeat(3);
    assert_eq!(picture::decode_all(&body, 3).unwrap().len(), 3);
    let error = picture::decode_all(&body, 2).unwrap_err();
    assert!(error.to_string().contains("more than 2"), "{error}");
    assert!(picture::decode_all(&body, 0).is_err());
    let body = sample_pair().repeat(4);
    assert_eq!(pair::decode_all(&body, 4).unwrap().len(), 4);
    assert!(pair::decode_all(&body, 3).is_err());
}

/// A compressed length beyond what arrived, up to the largest.
#[test]
fn a_claimed_length_beyond_the_body_is_cut_off() {
    for (mut good, at) in [(sample_picture(Mode::Lossless), 11), (sample_pair(), 10)] {
        good[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        let error = if at == 11 {
            picture::decode_one(&good).unwrap_err()
        } else {
            pair::decode_one(&good).unwrap_err()
        };
        assert!(error.to_string().contains("cut off"), "{error}");
    }
}
