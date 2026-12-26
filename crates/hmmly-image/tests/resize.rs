//! Area resize and the network input conversions.

use hmmly_image::ImageError;
use hmmly_image::resize::{
    imagenet_from_rgb8, imagenet_planar, rgb8_from_imagenet, rgba_to_planar_area,
};

/// Grey RGBA with full alpha from `f(x, y)`.
fn rgba(w: usize, h: usize, f: impl Fn(usize, usize) -> u8) -> Vec<u8> {
    let mut out = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let v = f(x, y);
            out.extend_from_slice(&[v, v, v, 255]);
        }
    }
    out
}

fn all_near(values: &[f32], expected: f32, within: f32) {
    for v in values {
        assert!((v - expected).abs() < within, "{v} is not {expected}");
    }
}

#[test]
fn constant_stays_constant() {
    let out = rgba_to_planar_area(37, 23, &rgba(37, 23, |_, _| 100), 10, 7).unwrap();
    assert_eq!(out.len(), 3 * 10 * 7);
    all_near(&out, 100.0 / 255.0, 1e-5);
}

#[test]
fn fine_checker_averages_to_the_middle() {
    let checker = rgba(64, 64, |x, y| if (x + y) % 2 == 0 { 0 } else { 255 });
    all_near(
        &rgba_to_planar_area(64, 64, &checker, 16, 16).unwrap(),
        0.5,
        1e-4,
    );
}

#[test]
fn two_working_resolutions_give_nearly_the_same_input() {
    let picture = |w: usize, h: usize| {
        rgba(w, h, |x, y| {
            u8::try_from((x * 100 / w) + (y * 100 / h)).unwrap()
        })
    };
    let small = rgba_to_planar_area(320, 180, &picture(320, 180), 64, 36).unwrap();
    let large = rgba_to_planar_area(1280, 720, &picture(1280, 720), 64, 36).unwrap();
    for (a, b) in small.iter().zip(&large) {
        assert!((a - b).abs() < 2.0 / 255.0, "{a} {b}");
    }
}

#[test]
fn a_network_input_converts_back_to_its_bytes() {
    let rgb: Vec<u8> = (0..=255).collect::<Vec<u8>>().repeat(3);
    let input = imagenet_from_rgb8(16, 16, &rgb).unwrap();
    assert_eq!(rgb8_from_imagenet(16, 16, &input).unwrap(), rgb);
}

/// Hashes of the output of the code this crate was moved from, for the same
/// picture: the networks depend on every bit.
#[test]
fn output_is_bit_identical_to_the_original() {
    let bytes: Vec<u8> = (0..37 * 23 * 4_usize)
        .map(|i| u8::try_from(i * 31 % 251).unwrap())
        .collect();
    for (ow, oh, expected) in [
        (10, 7, 0x648c_7413_c317_561a_u64),
        (37, 23, 0x7e15_5cbb_a0c8_0de5),
        (80, 50, 0xe87d_f64a_9375_ad4c),
    ] {
        let hash = imagenet_planar(37, 23, &bytes, ow, oh)
            .unwrap()
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
            });
        assert_eq!(hash, expected, "{ow}x{oh}");
    }
}

#[test]
fn wrong_sizes_are_errors() {
    let four = [0_u8; 4];
    assert_eq!(
        rgba_to_planar_area(2, 1, &four, 1, 1),
        Err(ImageError::Length {
            expected: 8,
            found: 4
        })
    );
    assert!(matches!(
        imagenet_planar(1, 1, &[0; 5], 1, 1),
        Err(ImageError::Length { .. })
    ));
    for (w, h, ow, oh) in [(0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 0, 1), (1, 1, 1, 0)] {
        assert_eq!(
            rgba_to_planar_area(w, h, &four, ow, oh),
            Err(ImageError::ZeroSize)
        );
    }
    for (ow, oh) in [(usize::MAX, 2), (usize::MAX / 8, 1), (1, usize::MAX / 8)] {
        assert_eq!(
            rgba_to_planar_area(1, 1, &four, ow, oh),
            Err(ImageError::TooLarge)
        );
    }
    assert_eq!(
        imagenet_from_rgb8(usize::MAX, 2, &four),
        Err(ImageError::TooLarge)
    );
    assert_eq!(imagenet_from_rgb8(0, 2, &[]), Err(ImageError::ZeroSize));
    assert!(matches!(
        imagenet_from_rgb8(1, 1, &four),
        Err(ImageError::Length { .. })
    ));
    assert!(matches!(
        rgb8_from_imagenet(2, 2, &[0.0; 3]),
        Err(ImageError::Length { .. })
    ));
    assert_eq!(rgb8_from_imagenet(2, 0, &[]), Err(ImageError::ZeroSize));
}
