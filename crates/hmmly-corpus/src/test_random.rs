//! A deterministic source for tests only; this crate ships no generator.

use hmmly_random::{RandomSource, SeededSource};

pub(crate) struct TestRandom(u32);

impl TestRandom {
    pub(crate) fn new(seed: u32) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9) | 1)
    }

    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
}

impl RandomSource for TestRandom {
    fn below(&mut self, n: usize) -> Option<usize> {
        (n > 0).then(|| usize::try_from(self.next()).unwrap() % n)
    }

    fn unit(&mut self) -> f32 {
        let high = u16::try_from(self.next() >> 16).unwrap();
        f32::from(high) / 65_536.0
    }
}

impl SeededSource for TestRandom {
    fn from_seed(seed: u64) -> Self {
        let low = u32::try_from(seed & u64::from(u32::MAX)).unwrap();
        let high = u32::try_from(seed >> 32).unwrap();
        Self::new(low ^ high.rotate_left(16))
    }
}
