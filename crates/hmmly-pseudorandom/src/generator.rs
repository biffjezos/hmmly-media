//! A tiny, dependency-free deterministic generator (`SplitMix64`). It is not
//! cryptographically secure and is not meant to be: it is seedable and
//! reproducible. Its output is predictable: never use it for passwords, keys,
//! tokens, nonces or any other secret.

use crate::{RandomSource, SeededPseudoRandom};

/// A seedable pseudo-random number generator, never for secrets.
#[derive(Debug, Clone)]
pub struct PseudoRandom {
    state: u64,
}

impl PseudoRandom {
    /// A generator that always produces the same sequence for `seed`.
    #[must_use]
    pub fn seed_from_u64(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Next raw 64-bit output (`SplitMix64`).
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform integer in `0..bound`, or `None` when `bound` is zero.
    ///
    /// Uses a modulo of the 64-bit output, which has a tiny bias: fine for
    /// sampling batches, not for anything that needs exact uniformity.
    pub fn gen_range(&mut self, bound: usize) -> Option<usize> {
        let bound = u64::try_from(bound).ok().filter(|b| *b > 0)?;
        usize::try_from(self.next_u64() % bound).ok()
    }

    /// Uniform `f32` in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        // The top 24 bits, evenly spread over [0, 1). Built from a 16-bit
        // and an 8-bit part, both exact in f32.
        let bits = self.next_u64() >> 40;
        let high = u16::try_from(bits >> 8).unwrap_or(u16::MAX);
        let low = u8::try_from(bits & 0xFF).unwrap_or(u8::MAX);
        (f32::from(high) * 256.0 + f32::from(low)) / 16_777_216.0
    }

    /// Standard normal sample via Box-Muller.
    pub fn next_gaussian(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

/// The interface the crates here draw through, for example BPE-Dropout.
impl RandomSource for PseudoRandom {
    fn below(&mut self, n: usize) -> Option<usize> {
        self.gen_range(n)
    }

    fn unit(&mut self) -> f32 {
        self.next_f32()
    }
}

impl SeededPseudoRandom for PseudoRandom {
    fn from_seed(seed: u64) -> Self {
        Self::seed_from_u64(seed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_random_source_interface_draws_the_same_sequence() {
        let (mut direct, mut shared) = (
            PseudoRandom::seed_from_u64(5),
            PseudoRandom::seed_from_u64(5),
        );
        let source: &mut dyn RandomSource = &mut shared;
        for _ in 0..32 {
            assert_eq!(source.below(10), direct.gen_range(10));
            assert_eq!(source.unit().to_bits(), direct.next_f32().to_bits());
        }
        assert_eq!(source.below(0), None);
    }

    /// The published first outputs of `SplitMix64` for seed 0: the sequence of a
    /// seed must never change.
    #[test]
    fn a_seed_gives_the_splitmix64_sequence() {
        let mut r = PseudoRandom::seed_from_u64(0);
        assert_eq!(r.next_u64(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(r.next_u64(), 0x6E78_9E6A_A1B9_65F4);
        assert_eq!(r.next_u64(), 0x06C4_5D18_8009_454F);
    }

    #[test]
    fn deterministic_for_same_seed() {
        let mut a = PseudoRandom::seed_from_u64(7);
        let mut b = PseudoRandom::seed_from_u64(7);
        for _ in 0..10 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn different_seeds_diverge() {
        let mut a = PseudoRandom::seed_from_u64(1);
        let mut b = PseudoRandom::seed_from_u64(2);
        assert_ne!(a.next_u64(), b.next_u64());
    }

    #[test]
    fn gen_range_stays_in_bounds_and_refuses_zero() {
        let mut r = PseudoRandom::seed_from_u64(123);
        for _ in 0..1000 {
            assert!(r.gen_range(17).is_some_and(|v| v < 17));
        }
        assert_eq!(r.gen_range(0), None);
    }

    #[test]
    fn next_f32_in_unit_interval() {
        let mut r = PseudoRandom::seed_from_u64(999);
        for _ in 0..1000 {
            assert!((0.0..1.0).contains(&r.next_f32()));
        }
    }

    #[test]
    fn gaussian_has_roughly_zero_mean_and_unit_variance() {
        let mut r = PseudoRandom::seed_from_u64(42);
        let n = 20_000_u16;
        let samples: Vec<f32> = (0..n).map(|_| r.next_gaussian()).collect();
        let count = f32::from(n);
        let mean: f32 = samples.iter().sum::<f32>() / count;
        let var: f32 = samples.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / count;
        assert!(mean.abs() < 0.1, "mean was {mean}");
        assert!((var - 1.0).abs() < 0.15, "var was {var}");
    }
}
