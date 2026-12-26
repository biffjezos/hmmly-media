//! The draws and the noise schedule.

/// The correction (in 0..1 units of the picture) is multiplied by this before
/// it is diffused: the colours by 2 (they change by about half the range at
/// most), the depth by 1 (in a hole it is the whole value), so both span about
/// -1..1.
pub const CORRECTION_SCALE: [f32; 4] = [2.0, 2.0, 2.0, 1.0];
/// Lowest noise level used in training.
pub const T_MIN: f32 = 0.02;
/// Highest noise level used in training.
pub const T_MAX: f32 = 0.98;
/// The usual start of a caller's state.
pub const RNG_START: u64 = 0x9e37_79b9_7f4a_7c15;

/// The next 64 bits of the sequence in `state` (xorshift64*). The caller owns
/// the state; the same state gives the same batches and the same noise. A state
/// of zero stays zero.
pub fn rand(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

/// The top 24 bits of a draw as a float, which holds them exactly.
#[expect(
    clippy::cast_precision_loss,
    reason = "a number below 2^24 converts exactly"
)]
pub(crate) fn top_bits(draw: u64) -> f32 {
    (draw >> 40) as f32
}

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
    let mut state = key.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xd1b5_4a32_d192_ed03;
    let unit = |state: &mut u64| (top_bits(rand(state)) + 1.0) / 16_777_218.0;
    rand(&mut state);
    let (a, b) = (unit(&mut state), unit(&mut state));
    (-2.0 * a.ln()).sqrt() * (2.0 * std::f32::consts::PI * b).cos()
}
