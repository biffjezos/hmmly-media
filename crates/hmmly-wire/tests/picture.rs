//! `FSDP` pictures.

use hmmly_wire::picture::{Kind, Mode, decode_all, decode_one, encode};
use miniz_oxide::deflate::compress_to_vec;

/// The low byte of a value that fits one.
fn byte(value: usize) -> u8 {
    u8::try_from(value).unwrap()
}

fn picture(w: usize, h: usize, f: impl Fn(usize, usize) -> [u8; 3]) -> Vec<u8> {
    let mut v = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            v.extend_from_slice(&f(x, y));
        }
    }
    v
}

#[test]
fn grey_pictures_are_exact_at_any_size() {
    for (w, h) in [(1, 1), (2, 2), (7, 5), (64, 33), (196, 196)] {
        let rgb = picture(w, h, |x, y| {
            let v = byte((x * 13 + y * 7) % 256);
            [v, v, v]
        });
        let b = encode(Kind::Depth, Mode::Sub420, w, h, &rgb).unwrap();
        let (p, used) = decode_one(&b).unwrap();
        assert_eq!(used, b.len());
        assert_eq!((p.kind, p.w, p.h), (Kind::Depth, w, h));
        assert_eq!(p.rgb, rgb, "{w}x{h}");
    }
}

#[test]
fn lossless_mode_returns_every_byte() {
    // noise, hard colour edges and every value 0..=255 in every channel: not one byte may change
    let mut state = 12345u32;
    let mut rnd = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 24) as u8
    };
    for (w, h) in [(1, 1), (3, 5), (64, 48), (131, 77)] {
        let noise: Vec<u8> = (0..w * h * 3).map(|_| rnd()).collect();
        for src in [
            noise,
            picture(
                w,
                h,
                |x, _| if x % 2 == 0 { [255, 0, 0] } else { [0, 0, 255] },
            ),
        ] {
            let (p, used) =
                decode_one(&encode(Kind::Seg, Mode::Lossless, w, h, &src).unwrap()).unwrap();
            assert!(used > 14);
            assert_eq!(p.rgb, src, "{w}x{h}");
        }
    }
}

#[test]
fn colour_is_close_where_it_is_smooth_and_far_where_it_is_not() {
    // smooth colour ramp: the 2x2 chroma average costs almost nothing
    let (w, h) = (96, 64);
    let ramp = picture(w, h, |x, y| [byte(x * 2), byte(y * 3), byte(255 - x - y)]);
    let (p, _) = decode_one(&encode(Kind::Seg, Mode::Sub420, w, h, &ramp).unwrap()).unwrap();
    let worst = ramp
        .iter()
        .zip(&p.rgb)
        .map(|(a, b)| (i32::from(*a) - i32::from(*b)).abs())
        .max()
        .unwrap();
    assert!(worst <= 3, "smooth ramp, worst channel error {worst}");
    // hard colour edge every pixel (red / blue stripes): the chroma is averaged away, this is the loss that has to be measured on pictures
    let stripes = picture(
        w,
        h,
        |x, _| if x % 2 == 0 { [255, 0, 0] } else { [0, 0, 255] },
    );
    let (q, _) = decode_one(&encode(Kind::Seg, Mode::Sub420, w, h, &stripes).unwrap()).unwrap();
    let err = stripes
        .iter()
        .zip(&q.rgb)
        .map(|(a, b)| (i32::from(*a) - i32::from(*b)).abs())
        .max()
        .unwrap();
    assert!(
        err > 50,
        "one-pixel colour stripes lose their colour ({err})"
    );
}

#[test]
fn a_request_can_hold_two_pictures_and_refuses_everything_else() {
    let a = picture(8, 8, |x, y| [byte(x * 30), byte(y * 30), 9]);
    let mut body = encode(Kind::Depth, Mode::Lossless, 8, 8, &a).unwrap();
    body.extend(encode(Kind::Seg, Mode::Sub420, 8, 4, &a[..8 * 4 * 3]).unwrap());
    let v = decode_all(&body, 8).unwrap();
    assert_eq!(v.len(), 2);
    assert_eq!(
        (v[0].kind, v[1].kind, v[1].w, v[1].h),
        (Kind::Depth, Kind::Seg, 8, 4)
    );
    assert!(
        decode_all(&[], 8)
            .unwrap_err()
            .to_string()
            .contains("no picture")
    );
    assert!(
        decode_all(b"nope, not a picture at all", 8)
            .unwrap_err()
            .to_string()
            .contains("FSDP")
    );
    // cut off
    assert!(
        decode_all(&body[..body.len() - 3], 8)
            .unwrap_err()
            .to_string()
            .contains("cut off")
    );
    // a wrong version, kind and size
    let mut bad = body.clone();
    bad[4] = 9;
    assert!(
        decode_all(&bad, 8)
            .unwrap_err()
            .to_string()
            .contains("format 9")
    );
    let mut bad = body.clone();
    bad[5] = 7;
    assert!(
        decode_all(&bad, 8)
            .unwrap_err()
            .to_string()
            .contains("kind 7")
    );
    let mut bad = body.clone();
    bad[6] = 5;
    assert!(
        decode_all(&bad, 8)
            .unwrap_err()
            .to_string()
            .contains("mode 5")
    );
    let mut bad = body.clone();
    bad[7] = 0;
    bad[8] = 0;
    assert!(decode_all(&bad, 8).is_err());
    // the data says one size, the header another: the decompressed length does not match
    let mut bad = body.clone();
    bad[7] = 9;
    assert!(decode_all(&bad, 8).is_err());
    // trailing garbage
    let mut more = body.clone();
    more.extend_from_slice(b"xx");
    assert!(decode_all(&more, 8).is_err());
}

#[test]
fn a_small_stream_cannot_claim_a_huge_picture() {
    // header says 4096 x 4096 (50 MB of planes) but the stream holds one byte: refused without allocating the picture
    let mut b = Vec::new();
    b.extend_from_slice(b"FSDP");
    b.extend_from_slice(&[1, 0]);
    b.extend_from_slice(&4096u16.to_le_bytes());
    b.extend_from_slice(&4096u16.to_le_bytes());
    let body = compress_to_vec(&[0u8; 1], 1);
    b.extend_from_slice(&u32::try_from(body.len()).unwrap().to_le_bytes());
    b.extend_from_slice(&body);
    assert!(decode_all(&b, 8).is_err());
    assert!(encode(Kind::Depth, Mode::Lossless, 5000, 10, &vec![0; 150_000]).is_err());
    assert!(encode(Kind::Depth, Mode::Lossless, 4, 4, &[0; 10]).is_err());
}

#[test]
fn a_flat_picture_is_tiny() {
    let rgb = picture(518, 518, |_, _| [90, 120, 60]);
    let b = encode(Kind::Depth, Mode::Sub420, 518, 518, &rgb).unwrap();
    assert!(b.len() < 2000, "{}", b.len());
}
