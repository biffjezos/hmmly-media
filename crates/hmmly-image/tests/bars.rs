//! Black bar detection.

use hmmly_image::ImageError;
use hmmly_image::bars::Bars;

/// A textured frame with black bars `[left, right, top, bottom]`.
fn frame(w: usize, h: usize, bars: [usize; 4], inside: u8) -> Vec<u8> {
    let [left, right, top, bottom] = bars;
    let mut out = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let black = x < left || x >= w - right || y < top || y >= h - bottom;
            let value = if black {
                0
            } else {
                inside.saturating_add(u8::try_from((x * 7 + y * 13) % 50).unwrap())
            };
            out.extend_from_slice(&[value, value, value, 255]);
        }
    }
    out
}

fn picture(w: usize, h: usize, frames: &[Vec<u8>]) -> (usize, usize, usize, usize) {
    let mut bars = Bars::new(w, h).unwrap();
    for f in frames {
        bars.add(f).unwrap();
    }
    bars.picture()
}

#[test]
fn bars_are_cut() {
    let side = frame(100, 60, [15, 10, 0, 0], 60);
    let frames = [side.clone(), side.clone(), side];
    assert_eq!(picture(100, 60, &frames), (15, 0, 75, 60));
    let bottom = frame(100, 60, [0, 0, 8, 6], 60);
    assert_eq!(picture(100, 60, &[bottom]), (0, 8, 100, 46));
}

#[test]
fn a_dark_scene_and_a_full_picture_are_kept_whole() {
    let dark = vec![5_u8; 100 * 60 * 4];
    assert_eq!(picture(100, 60, &[dark]), (0, 0, 100, 60));
    assert_eq!(
        picture(64, 48, &[frame(64, 48, [0, 0, 0, 0], 60)]),
        (0, 0, 64, 48)
    );
}

#[test]
fn wrong_sizes_are_errors() {
    assert_eq!(Bars::new(0, 1).unwrap_err(), ImageError::ZeroSize);
    assert_eq!(Bars::new(usize::MAX, 2).unwrap_err(), ImageError::TooLarge);
    assert_eq!(
        Bars::new(1, usize::MAX / 8).unwrap_err(),
        ImageError::TooLarge
    );
    let mut bars = Bars::new(4, 4).unwrap();
    for length in [0, 63, 65] {
        assert_eq!(
            bars.add(&vec![255; length]),
            Err(ImageError::Length {
                expected: 64,
                found: length
            })
        );
    }
    assert_eq!(bars.picture(), (0, 0, 4, 4));
}
