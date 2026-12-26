//! Area-averaging resize. A plain bilinear resize by 3x or more skips pixels and
//! aliases, so that a depth network reads a different picture depending on the
//! working resolution (measured: 5 % in median depth).

use crate::convert::{float, whole};
use crate::{ImageError, fits, size, zeroed};

/// Mean of the depth and segmentation networks' input channels.
pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
/// Standard deviation of those channels.
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Weights of the source samples for each of `out` output samples along an axis
/// of `n` source samples: an output sample covers `n/out` source samples (at
/// least one), centred where the output pixel centre falls.
fn axis(n: usize, out: usize) -> Result<Vec<(usize, Vec<f32>)>, ImageError> {
    let end = float(n)?;
    let ratio = end / float(out)?;
    let half = (ratio / 2.0).max(0.5);
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(out)
        .map_err(|_| ImageError::TooLarge)?;
    for i in 0..out {
        let centre = (float(i)? + 0.5) * ratio;
        let (lo, hi) = ((centre - half).max(0.0), (centre + half).min(end));
        let j0 = whole(lo.floor());
        let j1 = whole(hi.ceil()).min(n);
        let mut weights = Vec::new();
        for j in j0..j1 {
            let j = float(j)?;
            weights.push(((j + 1.0).min(hi) - j.max(lo)).max(0.0));
        }
        let sum: f32 = weights.iter().sum();
        for weight in &mut weights {
            *weight /= sum;
        }
        samples.push((j0, weights));
    }
    Ok(samples)
}

/// RGBA bytes `w` x `h` to planar RGB `ow` x `oh`, values 0 to 1, the red plane
/// first.
///
/// # Errors
///
/// See [`ImageError`].
pub fn rgba_to_planar_area(
    w: usize,
    h: usize,
    rgba: &[u8],
    ow: usize,
    oh: usize,
) -> Result<Vec<f32>, ImageError> {
    fits(rgba, w, h, 4)?;
    let mut out: Vec<f32> = zeroed(size(ow, oh, 3)?)?;
    // Horizontal pass: h rows x ow columns x 3.
    let mut tmp: Vec<f32> = zeroed(size(ow, h, 3)?)?;
    let (ax, ay) = (axis(w, ow)?, axis(h, oh)?);
    for y in 0..h {
        for (x, (j0, ws)) in ax.iter().enumerate() {
            for c in 0..3 {
                let mut s = 0.0;
                for (k, wt) in ws.iter().enumerate() {
                    s += wt * f32::from(rgba[(y * w + j0 + k) * 4 + c]);
                }
                tmp[(y * ow + x) * 3 + c] = s;
            }
        }
    }
    for (y, (j0, ws)) in ay.iter().enumerate() {
        for x in 0..ow {
            for c in 0..3 {
                let mut s = 0.0;
                for (k, wt) in ws.iter().enumerate() {
                    s += wt * tmp[((j0 + k) * ow + x) * 3 + c];
                }
                out[c * ow * oh + y * ow + x] = s / 255.0;
            }
        }
    }
    Ok(out)
}

/// RGBA bytes to the input of a network: `ow` x `oh`, area-averaged, planar
/// RGB, ImageNet-normalised.
///
/// # Errors
///
/// See [`ImageError`].
pub fn imagenet_planar(
    w: usize,
    h: usize,
    rgba: &[u8],
    ow: usize,
    oh: usize,
) -> Result<Vec<f32>, ImageError> {
    let mut out = rgba_to_planar_area(w, h, rgba, ow, oh)?;
    for (c, plane) in out.chunks_exact_mut(ow * oh).enumerate() {
        for v in plane {
            *v = (*v - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
        }
    }
    Ok(out)
}

/// Interleaved RGB bytes that already have the network's input size to its
/// input: planar, ImageNet-normalised, not resized.
///
/// # Errors
///
/// See [`ImageError`].
pub fn imagenet_from_rgb8(w: usize, h: usize, rgb: &[u8]) -> Result<Vec<f32>, ImageError> {
    fits(rgb, w, h, 3)?;
    let n = w * h;
    let mut out: Vec<f32> = zeroed(rgb.len())?;
    for (i, p) in rgb.as_chunks::<3>().0.iter().enumerate() {
        for c in 0..3 {
            out[c * n + i] = (f32::from(p[c]) / 255.0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
        }
    }
    Ok(out)
}

/// The inverse, for showing an input: a normalised planar input to interleaved
/// RGB bytes, rounded and clamped. A value that is not a number gives 0.
///
/// # Errors
///
/// See [`ImageError`].
pub fn rgb8_from_imagenet(w: usize, h: usize, input: &[f32]) -> Result<Vec<u8>, ImageError> {
    fits(input, w, h, 3)?;
    let n = w * h;
    let mut out: Vec<u8> = zeroed(input.len())?;
    for i in 0..n {
        for c in 0..3 {
            let v = (input[c * n + i] * IMAGENET_STD[c] + IMAGENET_MEAN[c]) * 255.0;
            out[i * 3 + c] = u8::try_from(whole(v.round().clamp(0.0, 255.0))).unwrap_or(0);
        }
    }
    Ok(out)
}
