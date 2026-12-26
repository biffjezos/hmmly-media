//! Network input of a pixel, crops and batches.

use hmmly_random::BitSource;

use crate::noise::top_bits;
use crate::{
    CH_DIFF, CH_IN, CH_IN_DIFF, CH_IN_V1, CORRECTION_SCALE, MIN_TRAIN, PATCH, Pair, PairError,
    Pairs, T_MAX, T_MIN, alpha_bar, gauss_at, group_of, is_diffusion, near_test, pixels,
};

/// Crops in one training step.
pub const BATCH: usize = 8;

/// Planes of the correction a diffusion network learns: colours and depth.
const DIFF_PLANES: usize = CH_DIFF - 1;

/// One training batch.
#[derive(Debug, Clone, PartialEq)]
pub struct Batch {
    /// `BATCH x cin x PATCH x PATCH` values.
    pub input: Vec<f32>,
    /// `BATCH x co x PATCH x PATCH` values.
    pub target: Vec<f32>,
    /// `BATCH x PATCH x PATCH` loss weights, all one.
    pub mask: Vec<f32>,
}

/// The render's colour at pixel `i` and whether there is one; grey otherwise.
/// `None` outside the pair.
#[must_use]
pub fn base_of(pair: &Pair, i: usize) -> Option<([f32; 3], bool)> {
    let at = i.checked_mul(4)?;
    let p = pair.render.get(at..at.checked_add(4)?)?;
    Some(if p[3] > 0 {
        ([f32::from(p[0]), f32::from(p[1]), f32::from(p[2])], true)
    } else {
        ([128.0; 3], false)
    })
}

/// The network's input at pixel `i`: colour (grey where none), hole mask,
/// inverse depth and the kind of surface (one-hot, all zero where the render
/// says nothing). A network of the first shape reads only the first five.
/// `None` outside the pair.
#[must_use]
pub fn pixel_input(pair: &Pair, i: usize) -> Option<[f32; CH_IN]> {
    let (base, has) = base_of(pair, i)?;
    let mut v = [0.0; CH_IN];
    for c in 0..3 {
        v[c] = base[c] / 255.0 - 0.5;
    }
    v[3] = if has { 1.0 } else { 0.0 };
    v[4] = f32::from(*pair.depth.get(i)?) / 255.0;
    if let Some(group) = group_of(*pair.render.get(i * 4 + 3)?) {
        v[CH_IN_V1 + group] = 1.0;
    }
    Some(v)
}

/// The channel counts a network of this data can have.
fn channels(cin: usize, co: usize) -> Result<(), PairError> {
    let input = (1..=CH_IN).contains(&cin) || cin == CH_IN_DIFF;
    if input && (co == 3 || co == 4) && (!is_diffusion(cin) || co == DIFF_PLANES) {
        Ok(())
    } else {
        Err(PairError::Channels { cin, co })
    }
}

/// Write the crop at `(cx, cy)` into slot `slot` of a batch (input
/// `cin x PATCH x PATCH`, target `co x PATCH x PATCH`: the colour change and,
/// for `co` 4, the change of the inverse depth), mirrored when `flip`.
///
/// # Errors
///
/// See [`PairError`]; nothing is written then.
pub fn put_crop(
    pair: &Pair,
    (cx, cy): (usize, usize),
    flip: bool,
    slot: usize,
    (cin, co): (usize, usize),
    input: &mut [f32],
    target: &mut [f32],
) -> Result<(), PairError> {
    channels(cin, co)?;
    pixels(pair).ok_or(PairError::Pair)?;
    let inside = |start: usize, side: usize| start.checked_add(PATCH).is_some_and(|e| e <= side);
    if !inside(cx, pair.w) || !inside(cy, pair.h) {
        return Err(PairError::Crop);
    }
    let area = PATCH * PATCH;
    let holds = |len: usize, per: usize| {
        slot.checked_add(1)
            .and_then(|n| n.checked_mul(per * area))
            .is_some_and(|end| end <= len)
    };
    if !holds(input.len(), cin) || !holds(target.len(), co) {
        return Err(PairError::Buffer);
    }
    for yy in 0..PATCH {
        for xx in 0..PATCH {
            let sx = cx + if flip { PATCH - 1 - xx } else { xx };
            let i = (cy + yy) * pair.w + sx;
            let (Some((base, _)), Some(values)) = (base_of(pair, i), pixel_input(pair, i)) else {
                return Err(PairError::Pair);
            };
            let at = yy * PATCH + xx;
            for c in 0..3 {
                target[(slot * co + c) * area + at] =
                    (f32::from(pair.truth[i * 4 + c]) - base[c]) / 255.0;
            }
            if co > 3 {
                // Where the real picture has no depth the target is "no
                // change", so nothing is learned from it.
                let real = pair.truth[i * 4 + 3];
                target[(slot * co + 3) * area + at] = if real > 0 {
                    (f32::from(real) - f32::from(pair.depth[i])) / 255.0
                } else {
                    0.0
                };
            }
            for (c, value) in values.iter().take(cin).enumerate() {
                input[(slot * cin + c) * area + at] = *value;
            }
        }
    }
    Ok(())
}

/// A draw below `n`, which is not zero.
fn draw(source: &mut impl BitSource, n: usize) -> usize {
    let n = u64::try_from(n).unwrap_or(u64::MAX).max(1);
    usize::try_from(source.next_bits() % n).unwrap_or(0)
}

/// The next training batch: random training pairs, random crops, mirrored at
/// random; for a diffusion network with noise. `None` while there are fewer
/// than [`MIN_TRAIN`] training pairs; nothing is drawn then.
///
/// The values depend on the draws of `source`, in this order: per crop its
/// pair, column, row and mirroring; then per crop of a diffusion batch its noise
/// level and one key per value for [`gauss_at`].
///
/// # Errors
///
/// [`PairError::Channels`].
pub fn next_batch<S: BitSource>(
    pairs: &Pairs,
    source: &mut S,
    (cin, co): (usize, usize),
) -> Result<Option<Batch>, PairError> {
    channels(cin, co)?;
    let train: Vec<&Pair> = pairs
        .samples()
        .iter()
        .filter(|s| !near_test(s.seq))
        .map(|s| &s.pair)
        .collect();
    if train.len() < MIN_TRAIN {
        return Ok(None);
    }
    let area = PATCH * PATCH;
    let mut input = vec![0.0; BATCH * cin * area];
    let mut target = vec![0.0; BATCH * co * area];
    for slot in 0..BATCH {
        let pair = train[draw(source, train.len())];
        let cx = draw(source, pair.w - PATCH + 1);
        let cy = draw(source, pair.h - PATCH + 1);
        let flip = source.next_bits() & 1 == 1;
        put_crop(
            pair,
            (cx, cy),
            flip,
            slot,
            (cin, co),
            &mut input,
            &mut target,
        )?;
    }
    if is_diffusion(cin) {
        add_noise(&mut input, &mut target, source);
    }
    Ok(Some(Batch {
        input,
        target,
        mask: vec![1.0; BATCH * area],
    }))
}

/// Turn a batch of corrections into diffusion training data: the target
/// becomes the clean scaled correction, and the extra input channels get it
/// with noise of a random level, and that level.
fn add_noise<S: BitSource>(input: &mut [f32], target: &mut [f32], source: &mut S) {
    let cin = CH_IN_DIFF;
    let area = PATCH * PATCH;
    for slot in 0..BATCH {
        let level = T_MIN + (T_MAX - T_MIN) * top_bits(source.next_bits()) / 16_777_216.0;
        let signal = alpha_bar(level);
        let (signal, noise) = (signal.sqrt(), (1.0 - signal).sqrt());
        for c in 0..DIFF_PLANES {
            for o in 0..area {
                let at = (slot * DIFF_PLANES + c) * area + o;
                let clean = (target[at] * CORRECTION_SCALE[c]).clamp(-1.0, 1.0);
                target[at] = clean;
                let eps = gauss_at::<S>(source.next_bits());
                input[(slot * cin + CH_IN + c) * area + o] = signal * clean + noise * eps;
            }
        }
        for o in 0..area {
            input[(slot * cin + CH_IN + DIFF_PLANES) * area + o] = level - 0.5;
        }
    }
}
