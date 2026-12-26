//! Pseudo-random numbers: the interfaces the `HMMly` media crates draw through
//! and the one generator, [`PseudoRandom`].
//!
//! **What it is:** a fixed sequence computed from a seed (`SplitMix64`). The
//! same seed always gives the same numbers, on every machine.
//!
//! **What it is for:** shuffling, sampling, initial weights, and tests and
//! training that can be repeated.
//!
//! **What it is not:** secure randomness. Whoever knows the seed or sees some
//! output can compute the rest. Passwords, keys, tokens and nonces must use the
//! operating system's source (`hmmly-security`), never this crate.

mod generator;

pub use generator::PseudoRandom;

/// A source of random draws, supplied by the caller.
///
/// Users of this trait must not rely on an implementation staying in range for
/// memory safety or to avoid panics: index with checked access.
pub trait RandomSource {
    /// A number in `0..n`, or `None` if `n` is zero.
    fn below(&mut self, n: usize) -> Option<usize>;

    /// A number in `[0, 1)`.
    fn unit(&mut self) -> f32;
}

/// A source that can also be started from a seed, for orders that have to be
/// rebuilt later instead of being stored: the same seed gives the same draws.
pub trait SeededPseudoRandom: RandomSource {
    /// A new source at the start of the sequence for `seed`.
    fn from_seed(seed: u64) -> Self
    where
        Self: Sized;
}
