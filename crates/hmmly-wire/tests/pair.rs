//! `FSDT` training pairs.

use hmmly_wire::pair::{decode_all, encode};

/// The low byte of a value that fits one.
fn byte(value: usize) -> u8 {
    u8::try_from(value).unwrap()
}

fn pair(w: usize, h: usize, k: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let n = w * h;
    let render: Vec<u8> = (0..n * 4).map(|i| byte((i * 7 + k * 13) % 251)).collect();
    let depth: Vec<u8> = (0..n).map(|i| byte((i / w + k) % 256)).collect();
    let truth: Vec<u8> = (0..n * 4).map(|i| byte((i * 3 + k) % 253)).collect();
    (render, depth, truth)
}

#[test]
fn two_pairs_come_back_exactly() {
    let (a, b) = (pair(80, 70, 1), pair(64, 64, 2));
    let mut body = encode(false, (80, 70), &a.0, &a.1, &a.2).unwrap();
    body.extend(encode(true, (64, 64), &b.0, &b.1, &b.2).unwrap());
    let got = decode_all(&body, 3).unwrap();
    assert_eq!(got.len(), 2);
    assert!(!got[0].far && got[1].far);
    assert_eq!((got[0].w, got[0].h), (80, 70));
    assert_eq!(got[0].render, a.0);
    assert_eq!(got[0].depth, a.1);
    assert_eq!(got[0].truth, a.2);
    assert_eq!(got[1].render, b.0);
    assert_eq!(got[1].truth, b.2);
}

#[test]
fn a_smooth_pair_is_much_smaller_than_raw() {
    let (w, h) = (128usize, 100usize);
    let render: Vec<u8> = (0..w * h)
        .flat_map(|i| [byte(i % w), 90, 40, 255])
        .collect();
    let depth = vec![120u8; w * h];
    let truth: Vec<u8> = (0..w * h)
        .flat_map(|i| [byte(i % w) / 2, 90, 40, 120])
        .collect();
    let body = encode(false, (w, h), &render, &depth, &truth).unwrap();
    assert!(body.len() * 20 < w * h * 9, "{} bytes", body.len());
}

#[test]
fn what_does_not_fit_is_refused_with_a_reason() {
    let (r, d, t) = pair(64, 64, 0);
    assert!(encode(false, (32, 64), &r, &d, &t).is_err(), "too small");
    assert!(
        encode(false, (64, 64), &r[..10], &d, &t).is_err(),
        "wrong planes"
    );
    let good = encode(false, (64, 64), &r, &d, &t).unwrap();
    assert!(
        decode_all(&[], 3)
            .unwrap_err()
            .to_string()
            .contains("empty")
    );
    assert!(
        decode_all(b"FSDP....", 3)
            .unwrap_err()
            .to_string()
            .contains("FSDT")
    );
    let mut v2 = good.clone();
    v2[4] = 9;
    assert!(
        decode_all(&v2, 3)
            .unwrap_err()
            .to_string()
            .contains("format 9")
    );
    assert!(
        decode_all(&good[..good.len() - 3], 3)
            .unwrap_err()
            .to_string()
            .contains("cut off")
    );
    let mut extra = good.clone();
    extra.extend_from_slice(b"junk");
    assert!(
        decode_all(&extra, 3)
            .unwrap_err()
            .to_string()
            .contains("pair 2")
    );
    // a header that claims a huge picture
    let mut big = good.clone();
    big[6..8].copy_from_slice(&60000u16.to_le_bytes());
    assert!(
        decode_all(&big, 3)
            .unwrap_err()
            .to_string()
            .contains("not accepted")
    );
    // a stream that inflates to more than the picture can hold
    let mut lie = good.clone();
    lie[8..10].copy_from_slice(&200u16.to_le_bytes());
    assert!(decode_all(&lie, 3).is_err());
}
