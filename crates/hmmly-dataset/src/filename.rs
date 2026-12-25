//! What a file name in the "artist - title" form says about a recording.

use std::collections::BTreeMap;

use serde::Deserialize;

use crate::{DatasetError, refuse};

/// What one file holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilenameKind {
    /// One track.
    Track,
    /// A whole album.
    Album,
}

/// Suffixes that name a variation of an album.
const VARIATIONS: [&str; 9] = [
    "anniversary edition",
    "extended mix",
    "alternate version",
    "remastered",
    "remix",
    "deluxe",
    "expanded",
    "live",
    "instrumental",
];
/// Further variations accepted only in parentheses.
const BRACKETED_VARIATIONS: [&str; 2] = ["remaster", "radio edit"];
/// What uploads are often labelled with that is not part of the title.
const NOISE: [&[&str]; 5] = [
    &["official", "video"],
    &["official", "audio"],
    &["lyric", "video"],
    &["music", "video"],
    &["lyrics"],
];

/// The name without folders, extension, quality tags such as `(320 kbps)` or
/// `720p`, and labels such as "official video".
#[must_use]
pub fn clean_stem(filename: &str) -> String {
    let name = filename.trim();
    let name = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let stem = name
        .rsplit_once('.')
        .filter(|(stem, ext)| !stem.is_empty() && !ext.is_empty())
        .map_or(name, |(stem, _)| stem);

    // Parentheses that hold only a tag go, with the tag.
    let mut kept = String::new();
    let mut rest = stem;
    while let Some(open) = rest.find('(') {
        let Some(close) = rest[open..].find(')').map(|at| open + at) else {
            break;
        };
        kept.push_str(&rest[..open]);
        if is_tag(&rest[open + 1..close]) {
            kept.push(' ');
        } else {
            kept.push_str(&rest[open..=close]);
        }
        rest = &rest[close + 1..];
    }
    kept.push_str(rest);

    let words: Vec<&str> = kept.split_whitespace().collect();
    let mut out = Vec::with_capacity(words.len());
    let mut at = 0;
    while let Some(word) = words.get(at) {
        if let Some(length) = noise_words(&words[at..]) {
            at += length;
            continue;
        }
        if !is_resolution(word) {
            out.push(*word);
        }
        at += 1;
    }
    out.join(" ")
}

/// How many of the first words are one of the labels.
fn noise_words(words: &[&str]) -> Option<usize> {
    NOISE
        .iter()
        .find(|label| {
            words.len() >= label.len()
                && label
                    .iter()
                    .zip(words)
                    .all(|(a, b)| a.eq_ignore_ascii_case(b))
        })
        .map(|label| label.len())
}

/// A vertical resolution such as `720p`.
fn is_resolution(word: &str) -> bool {
    word.strip_suffix(['p', 'P']).is_some_and(|digits| {
        (3..=4).contains(&digits.len()) && digits.bytes().all(|b| b.is_ascii_digit())
    })
}

/// Whether the content of parentheses is only a quality tag or a label.
fn is_tag(content: &str) -> bool {
    let content = content.trim();
    let words: Vec<&str> = content.split_whitespace().collect();
    let bitrate = content
        .to_ascii_lowercase()
        .strip_suffix("kbps")
        .is_some_and(|n| {
            let n = n.trim_end();
            !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())
        });
    bitrate || is_resolution(content) || noise_words(&words) == Some(words.len())
}

/// The artist and title. They are separated by `" - "`, or by three or more
/// hyphens, in which case single hyphens stand for spaces.
fn artist_and_title(stem: &str) -> Option<(String, String)> {
    let (artist, title) = if let Some((artist, title)) = stem.split_once(" - ") {
        (artist.to_owned(), title.to_owned())
    } else {
        let (artist, title) = stem.split_once("---")?;
        let spaced = |part: &str| part.replace('-', " ");
        (spaced(artist), spaced(title))
    };
    let (artist, title) = (artist.trim(), title.trim());
    (!artist.is_empty() && !title.is_empty()).then(|| (artist.to_owned(), title.to_owned()))
}

/// Descriptive metadata from a file name. It gives no `artist_id`: a displayed
/// name is not a stable identity.
///
/// # Errors
///
/// The name is not "artist - title", or nothing is left of the title.
pub fn parse_filename_metadata(
    filename: &str,
    kind: FilenameKind,
) -> Result<BTreeMap<String, String>, DatasetError> {
    let stem = clean_stem(filename);
    let Some((artist, title)) = artist_and_title(&stem) else {
        return refuse("Filename must use the 'artist - title' format.");
    };
    let mut title = title.as_str();
    let mut metadata = BTreeMap::new();
    let mut set = |key: &str, value: &str| metadata.insert(key.to_owned(), value.to_owned());
    set("artist_name", &artist);

    if let Some(open) = title.rfind('(')
        && title.ends_with(')')
    {
        let suffix = title[open + 1..title.len() - 1].trim();
        let key = if suffix.len() == 4 && suffix.bytes().all(|b| b.is_ascii_digit()) {
            Some("release_year")
        } else if suffix.is_empty() {
            None
        } else if kind == FilenameKind::Track {
            Some("track_version")
        } else {
            let lower = suffix.to_ascii_lowercase();
            VARIATIONS
                .iter()
                .chain(&BRACKETED_VARIATIONS)
                .any(|v| *v == lower)
                .then_some("album_variation")
        };
        if let Some(key) = key {
            set(key, suffix);
            title = title[..open].trim();
        }
    }

    if kind == FilenameKind::Album {
        let lower = title.to_ascii_lowercase();
        let variation = VARIATIONS.iter().find(|v| {
            lower
                .strip_suffix(**v)
                .is_some_and(|before| before.ends_with(' '))
        });
        if let Some(variation) = variation {
            let (before, found) = title.split_at(title.len() - variation.len());
            set("album_variation", found);
            title = before.trim();
        }
    }
    if title.is_empty() {
        return refuse("Filename title must not be empty.");
    }
    let key = match kind {
        FilenameKind::Track => "track_name",
        FilenameKind::Album => "album_name",
    };
    set(key, title);
    Ok(metadata)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(name: &str, kind: FilenameKind) -> Vec<(String, String)> {
        parse_filename_metadata(name, kind)
            .unwrap()
            .into_iter()
            .collect()
    }

    fn pairs(list: &[(&str, &str)]) -> Vec<(String, String)> {
        list.iter()
            .map(|&(a, b)| (a.to_owned(), b.to_owned()))
            .collect()
    }

    #[test]
    fn a_track_with_a_version() {
        assert_eq!(
            parsed(
                "a/Massive Attack - Teardrop (Live Version).flac",
                FilenameKind::Track
            ),
            pairs(&[
                ("artist_name", "Massive Attack"),
                ("track_name", "Teardrop"),
                ("track_version", "Live Version")
            ])
        );
    }

    #[test]
    fn an_album_with_a_variation_and_a_year() {
        assert_eq!(
            parsed(
                "Portishead - Dummy Remastered (1994).wav",
                FilenameKind::Album
            ),
            pairs(&[
                ("album_name", "Dummy"),
                ("album_variation", "Remastered"),
                ("artist_name", "Portishead"),
                ("release_year", "1994")
            ])
        );
    }

    #[test]
    fn hyphenated_names_and_upload_labels() {
        assert_eq!(
            parsed("massive-attack---safe-from-harm.mp3", FilenameKind::Track),
            pairs(&[
                ("artist_name", "massive attack"),
                ("track_name", "safe from harm")
            ])
        );
        assert_eq!(
            clean_stem("A - B (Official Video) (320 kbps) 1080p Lyrics.mp4"),
            "A - B"
        );
        assert_eq!(
            clean_stem("A - B (Lyrical) (1999).mp3"),
            "A - B (Lyrical) (1999)"
        );
    }

    #[test]
    fn unclear_names_are_refused() {
        for name in ["unknown-title.flac", "Artist - .wav", "--- x.wav", "(a - b"] {
            let result = parse_filename_metadata(name, FilenameKind::Album);
            assert_eq!(result.is_err(), name != "(a - b", "{name}");
        }
    }
}
