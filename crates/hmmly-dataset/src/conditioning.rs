//! The values a model is conditioned on, taken from an item's metadata.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::{DatasetError, refuse};

const KEYS: [&str; 8] = [
    "genre",
    "mood",
    "key",
    "instrumentation",
    "tempo_bpm",
    "artist_name",
    "track_name",
    "release_year",
];
/// Characters kept of a text value.
const MAX_CHARS: usize = 256;

/// The known values that are not blank: `tempo_bpm` as a number, the rest as
/// lowercase text of at most 256 characters.
///
/// # Errors
///
/// A tempo that is not a number from 20 to 300.
pub fn conditioning(
    metadata: &BTreeMap<String, String>,
) -> Result<BTreeMap<String, Value>, DatasetError> {
    let mut values = BTreeMap::new();
    for key in KEYS {
        let Some(value) = metadata
            .get(key)
            .map(|v| v.trim())
            .filter(|v| !v.is_empty())
        else {
            continue;
        };
        let value = if key == "tempo_bpm" {
            let Some(tempo) = value
                .parse::<f64>()
                .ok()
                .filter(|t| (20.0..=300.0).contains(t))
            else {
                return refuse("tempo_bpm must be between 20 and 300.");
            };
            Value::from(tempo)
        } else {
            Value::from(
                value
                    .chars()
                    .take(MAX_CHARS)
                    .collect::<String>()
                    .to_lowercase(),
            )
        };
        values.insert(key.to_owned(), value);
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(list: &[(&str, &str)]) -> Result<BTreeMap<String, Value>, DatasetError> {
        conditioning(
            &list
                .iter()
                .map(|&(a, b)| (a.to_owned(), b.to_owned()))
                .collect(),
        )
    }

    #[test]
    fn known_values_are_normalised() {
        let long = "A".repeat(300);
        let got = run(&[
            ("genre", " Trip Hop "),
            ("mood", "  "),
            ("tempo_bpm", "90"),
            ("key", &long),
            ("other", "x"),
        ])
        .unwrap();
        assert_eq!(got.len(), 3);
        assert_eq!(got["genre"], "trip hop");
        assert_eq!(got["tempo_bpm"], 90.0);
        assert_eq!(got["key"].as_str().unwrap(), "a".repeat(256));
    }

    #[test]
    fn a_bad_tempo_is_refused() {
        for tempo in ["19.9", "301", "NaN", "inf", "fast"] {
            assert!(run(&[("tempo_bpm", tempo)]).is_err(), "{tempo}");
        }
    }
}
