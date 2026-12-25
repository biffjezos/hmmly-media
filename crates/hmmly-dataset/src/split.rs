//! The deterministic train, validation and test split.

use std::collections::HashMap;

use sha2::{Digest, Sha256};

use crate::{DatasetError, DatasetItem, DatasetSplit, refuse};

/// `count` as `f64`; exact for any real item count.
fn as_f64(count: usize) -> f64 {
    f64::from(u32::try_from(count).unwrap_or(u32::MAX))
}

/// Assign every item a split, keeping each artist (or without one, each
/// recording) in one. Groups are ordered by size, then by the SHA-256 of seed
/// and group; the first three fill the three splits and each later one goes to
/// the split furthest below its ratio.
///
/// # Errors
///
/// No seed, ratios that are not positive and summing to 1, or fewer than three
/// groups. Nothing is changed then.
pub fn assign_splits(
    items: &mut [DatasetItem],
    seed: &str,
    train_ratio: f64,
    validation_ratio: f64,
    test_ratio: f64,
) -> Result<(), DatasetError> {
    if items.is_empty() || seed.trim().is_empty() {
        return refuse("Split assignment requires items and a non-empty seed.");
    }
    let ratios = [train_ratio, validation_ratio, test_ratio];
    if ratios.iter().any(|r| !r.is_finite() || *r <= 0.0)
        || (ratios.iter().sum::<f64>() - 1.0).abs() > 1e-6
    {
        return refuse("Split ratios must be positive finite values summing to 1.");
    }

    let mut groups = HashMap::<String, Vec<usize>>::new();
    for (index, item) in items.iter().enumerate() {
        groups.entry(item.group()).or_default().push(index);
    }
    if groups.len() < 3 {
        return refuse(
            "At least three independent artist/audio groups are required to populate train, validation, and test.",
        );
    }
    let mut ordered: Vec<_> = groups
        .into_iter()
        .map(|(key, indices)| {
            let digest = Sha256::new()
                .chain_update(seed.as_bytes())
                .chain_update(key.as_bytes())
                .finalize();
            (indices, digest)
        })
        .collect();
    ordered.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

    let total = as_f64(items.len());
    let names = [
        DatasetSplit::Train,
        DatasetSplit::Validation,
        DatasetSplit::Test,
    ];
    let targets = ratios.map(|ratio| total * ratio);
    let mut counts = [0_usize; 3];
    for (number, (indices, _)) in ordered.iter().enumerate() {
        let chosen = if number < 3 {
            number
        } else {
            let short = |at: usize| targets[at] - as_f64(counts[at]);
            // The earlier split on a tie.
            (1..3).fold(
                0,
                |best, at| if short(at) > short(best) { at } else { best },
            )
        };
        for &index in indices {
            items[index].split = names[chosen];
        }
        counts[chosen] += indices.len();
    }
    Ok(())
}
