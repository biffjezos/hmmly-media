//! `FSDR` answers.

use hmmly_wire::reply::{DEPTH_UNIT, Reply, decode, encode, quantise};

#[test]
fn round_trip() {
    let r = Reply {
        depth: Some((3, (0..9).map(|i| i * 1000).collect())),
        seg: Some((4, 2, vec![0, 1, 2, 3, 4, 5, 6, 18])),
        ms_decode: 1.5,
        ms_depth: 20.0,
        ms_seg: 7.25,
    };
    assert_eq!(decode(&encode(&r).unwrap()).unwrap(), r);
    let only_seg = Reply {
        seg: r.seg.clone(),
        ..Reply::default()
    };
    assert_eq!(decode(&encode(&only_seg).unwrap()).unwrap(), only_seg);
}

#[test]
fn refuses_what_does_not_fit() {
    let r = Reply {
        depth: Some((2, vec![1, 2, 3])),
        ..Reply::default()
    };
    assert!(encode(&r).is_err());
    let mut b = encode(&Reply {
        depth: Some((2, vec![1, 2, 3, 4])),
        ..Reply::default()
    })
    .unwrap();
    assert!(decode(&b[..b.len() - 1]).is_err());
    b[4] = 9;
    assert!(decode(&b).unwrap_err().to_string().contains("format 9"));
    assert!(decode(b"nope").is_err());
}

#[test]
fn a_smooth_map_is_smaller_and_wraps_correctly() {
    // a ramp that crosses the 8-bit and the 16-bit wrap of the difference coding, and a big flat part
    let side = 64;
    let d: Vec<u16> = (0..side * side)
        .map(|i| {
            if i % side < 40 {
                u16::try_from((i % side) * 700).unwrap()
            } else {
                u16::MAX - u16::try_from(i % 7).unwrap()
            }
        })
        .collect();
    let r = Reply {
        depth: Some((side, d)),
        seg: Some((16, 16, vec![3; 256])),
        ..Reply::default()
    };
    let b = encode(&r).unwrap();
    assert!(b.len() < side * side * 2 / 2, "{}", b.len());
    assert_eq!(decode(&b).unwrap(), r);
}

#[test]
fn depth_units() {
    assert_eq!(quantise(1.0), 256);
    assert_eq!(quantise(-3.0), 0);
    assert_eq!(quantise(f32::NAN), 0);
    assert_eq!(quantise(1000.0), 65535);
    // a step of 1/256 m: the error of a depth is at most half of it
    for v in [0.3_f32, 7.77, 80.0] {
        assert!((f32::from(quantise(v)) / DEPTH_UNIT - v).abs() <= 0.5 / DEPTH_UNIT + 1e-6);
    }
}
