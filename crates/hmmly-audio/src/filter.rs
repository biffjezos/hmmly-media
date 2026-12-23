//! Windowed-sinc filter weights, one set per resampling phase.

/// Zero crossings of the sinc kept on each side.
const ZERO_CROSSINGS: u64 = 16;
/// Pass band as a percentage of the narrower Nyquist frequency.
const ROLL_OFF_PERCENT: u64 = 95;

/// The filter for one pair of rates.
#[derive(Debug)]
pub(crate) struct Filter {
    /// Input frames used on each side of an output position.
    half: u32,
    /// Cutoff relative to the source Nyquist frequency.
    cutoff: f32,
    /// Target rate and its common divisor with the source rate.
    target: u32,
    step: u32,
    /// Weights per phase, computed on first use.
    phases: Vec<Vec<f32>>,
}

/// `value` as `f32`; exact below 2^24, far above any value used here.
pub(crate) fn to_f32(value: u32) -> f32 {
    let [a, b, c, d] = value.to_be_bytes();
    f32::from(u16::from_be_bytes([a, b])) * 65_536.0 + f32::from(u16::from_be_bytes([c, d]))
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn sinc(x: f32) -> f32 {
    if x.abs() < 1e-6 {
        1.0
    } else {
        let t = std::f32::consts::PI * x;
        t.sin() / t
    }
}

impl Filter {
    /// Both rates must already be validated (non-zero, bounded).
    pub(crate) fn new(source: u32, target: u32) -> Self {
        let step = gcd(source, target);
        let widest = u64::from(source.max(target));
        let half = (ZERO_CROSSINGS * 100 * widest).div_ceil(ROLL_OFF_PERCENT * u64::from(target));
        let ratio = (to_f32(target) / to_f32(source)).min(1.0);
        Self {
            half: u32::try_from(half).unwrap_or(u32::MAX),
            cutoff: 0.95 * ratio,
            target,
            step,
            phases: vec![Vec::new(); usize::try_from(target / step).unwrap_or(0)],
        }
    }

    pub(crate) fn half(&self) -> u32 {
        self.half
    }

    /// Weights for the input frames `centre - half + 1 ..= centre + half`,
    /// where the output lies `remainder / target` after `centre`. They sum to 1.
    pub(crate) fn weights(&mut self, remainder: u32) -> &[f32] {
        let index = usize::try_from(remainder / self.step).unwrap_or(0);
        let phase = &mut self.phases[index];
        if phase.is_empty() {
            let fraction = to_f32(remainder) / to_f32(self.target);
            let width = to_f32(self.half + 1);
            let mut sum = 0.0;
            for k in 0..self.half * 2 {
                // Distance from input frame `centre - half + 1 + k`.
                let distance = fraction + to_f32(self.half - 1) - to_f32(k);
                let window = 0.5 + 0.5 * (std::f32::consts::PI * distance / width).cos();
                let weight = self.cutoff * sinc(self.cutoff * distance) * window;
                sum += weight;
                phase.push(weight);
            }
            for weight in phase.iter_mut() {
                *weight /= sum;
            }
        }
        phase
    }
}
