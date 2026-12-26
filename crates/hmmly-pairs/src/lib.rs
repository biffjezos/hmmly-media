//! The data a cleaning network trains on, the same in the page and on the
//! compute server.
//!
//! A pair ([`hmmly_wire::pair::Pair`]) is the patch render seen from a new pose
//! (RGBA, alpha 0 where nothing landed), its depth (255 / (1 + z / 8), 0 none)
//! and the real picture there (RGBD). [`Pairs`] keeps the newest of them and
//! holds contiguous blocks out of training; [`next_batch`] draws random
//! mirrored crops and, for a diffusion network, adds the noise.
//!
//! The network reads per pixel the render's colour (grey where none), a hole
//! mask, the inverse depth and the kind of surface, and learns the correction
//! added to the render's colour (and depth).
//!
//! Draws come from [`hmmly_pseudorandom::PseudoRandom`], whose state the caller owns: the same
//! seed gives the same batches.

use std::fmt;

mod batch;
mod noise;
mod ring;

pub use batch::{BATCH, Batch, base_of, next_batch, pixel_input, put_crop};
pub use hmmly_wire::pair::{PATCH, Pair};
pub use noise::{CORRECTION_SCALE, T_MAX, T_MIN, alpha_bar, gauss_at};
pub use ring::{BLOCK, GAP, MIN_TRAIN, Pairs, SPLIT, Sample, is_test, near_test};

/// Input channels of the first network shape: colour (3), hole mask, inverse
/// depth.
pub const CH_IN_V1: usize = 5;
/// Kinds of surface the render tells the network about, carried by its alpha:
/// ground, buildings, vegetation, anything else.
pub const NGROUPS: usize = 4;
/// Input channels of the current shape: the first five and one per kind.
pub const CH_IN: usize = CH_IN_V1 + NGROUPS;
/// Channels a diffusion network reads on top: the noisy correction (three
/// colours and the depth) and the noise level.
pub const CH_DIFF: usize = 5;
/// Input channels of a diffusion network.
pub const CH_IN_DIFF: usize = CH_IN + CH_DIFF;

/// Whether a network with `cin` input channels is a diffusion network.
#[must_use]
pub fn is_diffusion(cin: usize) -> bool {
    cin == CH_IN_DIFF
}

/// Which kind of surface a render pixel is, from its alpha: `32 * (kind + 1)`;
/// alpha 0 and 255 say nothing.
#[must_use]
pub fn group_of(alpha: u8) -> Option<usize> {
    let group = usize::from(alpha / 32);
    (alpha.is_multiple_of(32) && (1..=NGROUPS).contains(&group)).then(|| group - 1)
}

/// The alpha that says "a surface of this kind was drawn here"; a kind beyond
/// the last counts as the last.
#[must_use]
pub fn alpha_of(group: usize) -> u8 {
    u8::try_from(32 * (group.min(NGROUPS - 1) + 1)).unwrap_or(u8::MAX)
}

/// Why a pair or a batch was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairError {
    /// The pair is smaller than a crop, too large, or its planes do not have
    /// the sizes its width and height say.
    Pair,
    /// Channel counts no network of this data has.
    Channels {
        /// Input channels asked for.
        cin: usize,
        /// Output channels asked for.
        co: usize,
    },
    /// A crop that does not lie inside the pair.
    Crop,
    /// A batch buffer too short for the slot.
    Buffer,
}

impl fmt::Display for PairError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pair => write!(f, "the pair's size or planes do not fit"),
            Self::Channels { cin, co } => {
                write!(f, "no network reads {cin} channels and gives {co}")
            }
            Self::Crop => write!(f, "the crop does not lie inside the pair"),
            Self::Buffer => write!(f, "the batch buffer is too short"),
        }
    }
}

impl std::error::Error for PairError {}

/// `width * height`, when every plane of `pair` has the size it says.
fn pixels(pair: &Pair) -> Option<usize> {
    let n = pair.w.checked_mul(pair.h)?;
    let four = n.checked_mul(4)?;
    (pair.render.len() == four && pair.depth.len() == n && pair.truth.len() == four).then_some(n)
}
