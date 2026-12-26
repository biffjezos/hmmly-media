//! The noise schedule.

use hmmly_pseudorandom::PseudoRandom;

/// The correction (in 0..1 units of the picture) is multiplied by this before
/// it is diffused: the colours by 2 (they change by about half the range at
/// most), the depth by 1 (in a hole it is the whole value), so both span about
/// -1..1.
pub const CORRECTION_SCALE: [f32; 4] = [2.0, 2.0, 2.0, 1.0];
/// Lowest noise level used in training.
pub const T_MIN: f32 = 0.02;
/// Highest noise level used in training.
pub const T_MAX: f32 = 0.98;
/// The cosine schedule: the share of the signal left at noise level `t`.
#[must_use]
pub fn alpha_bar(t: f32) -> f32 {
    let c = (t * std::f32::consts::FRAC_PI_2).cos();
    c * c
}

/// A standard normal number from a counter: the same counter always gives the
/// same number, so the noise of a place does not flicker.
#[must_use]
pub fn gauss_at(key: u64) -> f32 {
    let mut rng = PseudoRandom::seed_from_u64(
        key.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xd1b5_4a32_d192_ed03,
    );
    // In (0, 1): the logarithm of zero has no value.
    let unit = |rng: &mut PseudoRandom| (rng.next_f32() * 16_777_216.0 + 1.0) / 16_777_218.0;
    rng.next_u64();
    let (a, b) = (unit(&mut rng), unit(&mut rng));
    (-2.0 * a.ln()).sqrt() * (2.0 * std::f32::consts::PI * b).cos()
}
