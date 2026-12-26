//! Planes as prediction residuals, so that they deflate well.

/// Prediction of a sample from its neighbours: the median edge detector of
/// LOCO-I (the median of left, above and left + above - above-left), which
/// follows an edge instead of smearing across it.
fn predict(left: u8, above: u8, corner: u8) -> u8 {
    let (low, high) = (left.min(above), left.max(above));
    if corner >= high {
        low
    } else if corner <= low {
        high
    } else {
        // `corner` lies between the two, so this does too.
        high - (corner - low)
    }
}

/// The prediction for `(x, y)` of a plane `w` wide whose samples before it are
/// known.
fn predicted(plane: &[u8], w: usize, x: usize, y: usize) -> u8 {
    let left = if x > 0 {
        plane[y * w + x - 1]
    } else if y > 0 {
        plane[(y - 1) * w]
    } else {
        0
    };
    let above = if y > 0 { plane[(y - 1) * w + x] } else { left };
    let corner = if x > 0 && y > 0 {
        plane[(y - 1) * w + x - 1]
    } else {
        above
    };
    predict(left, above, corner)
}

/// Append the residuals of a `w` x `h` plane.
pub(crate) fn residuals(w: usize, h: usize, plane: &[u8], out: &mut Vec<u8>) {
    for y in 0..h {
        for x in 0..w {
            out.push(plane[y * w + x].wrapping_sub(predicted(plane, w, x, y)));
        }
    }
}

/// The `w` x `h` plane of these residuals.
pub(crate) fn restore(w: usize, h: usize, residuals: &[u8]) -> Vec<u8> {
    let mut plane = vec![0_u8; w * h];
    for y in 0..h {
        for x in 0..w {
            plane[y * w + x] = residuals[y * w + x].wrapping_add(predicted(&plane, w, x, y));
        }
    }
    plane
}
