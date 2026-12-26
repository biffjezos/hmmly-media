//! The source of randomness that `HMMly` media crates take from their caller.
//!
//! This crate defines the interface only and ships no generator.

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
pub trait SeededSource: RandomSource {
    /// A new source at the start of the sequence for `seed`.
    fn from_seed(seed: u64) -> Self
    where
        Self: Sized;
}
