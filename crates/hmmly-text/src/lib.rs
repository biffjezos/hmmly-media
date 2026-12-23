//! Text preparation: turns raw source text (pasted, uploaded, or fetched from
//! a URL) into clean text.

mod html;
pub mod qa;
pub mod screenplay;
pub mod source_kind;

use hmmly_tokenizer::{Encoding, Tokenizer, TokenizerError};
pub use html::strip_html;

/// Widest indentation [`normalize_whitespace`] keeps, in spaces.
const MAX_INDENT: usize = 40;

/// Cut the Project Gutenberg licence text off a book: everything up to and
/// including the `*** START OF … PROJECT GUTENBERG …` line, and everything from
/// the `*** END OF …` line (or the older "End of the Project Gutenberg …" line)
/// on. A text with no such markers comes back as it is.
#[must_use]
pub fn strip_gutenberg(input: &str) -> String {
    let lower = input.to_ascii_lowercase();
    let mut start = 0usize;
    let mut end = input.len();
    let mut offset = 0usize;
    for line in lower.split_inclusive('\n') {
        let next = offset + line.len();
        let marked = line.contains("project gutenberg");
        if marked && line.contains("*** start of") && start == 0 {
            start = next;
        } else if marked
            && start > 0
            && end == input.len()
            && (line.contains("*** end of")
                || line
                    .trim_start()
                    .starts_with("end of the project gutenberg")
                || line.trim_start().starts_with("end of project gutenberg"))
        {
            end = offset;
        }
        offset = next;
    }
    if start >= end {
        return input.to_string();
    }
    input[start..end].to_string()
}

/// Collapse runs of whitespace within each line, collapse blank-line runs down
/// to at most one, and trim trailing whitespace, but keep each line's *leading*
/// indentation. Plain-text script exports often use indentation as the only
/// signal separating headings, character cues, dialogue and action.
#[must_use]
pub fn normalize_whitespace(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut blank_run = false;
    for line in input.lines() {
        let cleaned = clean_line(line);
        if cleaned.is_empty() {
            if !blank_run && !out.is_empty() {
                out.push('\n');
            }
            blank_run = true;
        } else {
            blank_run = false;
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&cleaned);
        }
    }
    out.truncate(out.trim_end().len());
    out
}

/// Clean one line: expand tabs and cap the indentation, collapse runs of
/// whitespace in the body to one space, trim the end. Blank lines become empty.
fn clean_line(line: &str) -> String {
    let body = line.trim_start_matches([' ', '\t']);
    let indent = &line[..line.len() - body.len()];
    let width = indent
        .chars()
        .map(|c| if c == '\t' { 4 } else { 1 })
        .sum::<usize>()
        .min(MAX_INDENT);
    let body = collapse_spaces(body.trim_end());
    if body.is_empty() {
        body
    } else {
        format!("{}{body}", " ".repeat(width))
    }
}

fn collapse_spaces(s: &str) -> String {
    let mut result = String::with_capacity(s.len());
    let mut prev_space = false;
    for c in s.chars() {
        let is_space = c.is_whitespace();
        if !is_space {
            result.push(c);
        } else if !prev_space {
            result.push(' ');
        }
        prev_space = is_space;
    }
    result
}

/// What preparing a source produced, so a caller need not recount.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedStats {
    /// Characters in the cleaned text.
    pub char_count: usize,
    /// Bytes in the cleaned text.
    pub byte_count: usize,
    /// Token ids the cleaned text encodes to.
    pub token_count: usize,
}

/// Clean raw source text and tokenize it in one step. HTML has its markup
/// stripped; other text has any Project Gutenberg licence cut.
///
/// # Errors
///
/// Any [`TokenizerError`] from encoding.
pub fn prepare(
    tokenizer: &Tokenizer,
    raw: &str,
    is_html: bool,
) -> Result<(String, Vec<u32>, PreparedStats), TokenizerError> {
    let stripped = if is_html {
        strip_html(raw)
    } else {
        strip_gutenberg(raw)
    };
    let cleaned = normalize_whitespace(&stripped);
    let tokens = tokenizer.encode(&cleaned, &mut Encoding::Plain)?;
    let stats = PreparedStats {
        char_count: cleaned.chars().count(),
        byte_count: cleaned.len(),
        token_count: tokens.len(),
    };
    Ok((cleaned, tokens, stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_internal_whitespace_and_blank_lines() {
        let input = "  Hello   world  \n\n\n\nSecond   paragraph.\n\n";
        assert_eq!(
            normalize_whitespace(input),
            "  Hello world\n\nSecond paragraph."
        );
    }

    #[test]
    fn preserves_screenplay_indentation() {
        let input = "INT. KITCHEN - DAY\n\n          JANE\n     Where were you?\n";
        assert_eq!(
            normalize_whitespace(input),
            "INT. KITCHEN - DAY\n\n          JANE\n     Where were you?"
        );
    }

    #[test]
    fn tabs_are_expanded_and_indentation_capped() {
        assert_eq!(clean_line("\tfoo"), "    foo");
        let huge_indent = " ".repeat(500) + "x";
        assert_eq!(clean_line(&huge_indent), " ".repeat(MAX_INDENT) + "x");
    }

    #[test]
    fn prepare_end_to_end() {
        let (text, tokens, stats) =
            prepare(&Tokenizer::byte_level(), "<p>Hi   there</p>", true).unwrap();
        assert_eq!(text, "Hi there");
        assert_eq!(tokens.len(), stats.token_count);
        assert_eq!(stats.byte_count, "Hi there".len());
        assert_eq!(stats.char_count, 8);
    }

    #[test]
    fn prepare_plain_text_is_not_html_stripped() {
        let (text, _, _) = prepare(&Tokenizer::byte_level(), "a < b and b > c", false).unwrap();
        assert_eq!(text, "a < b and b > c");
    }

    #[test]
    fn gutenberg_licence_is_cut_from_both_ends() {
        let book = "The Project Gutenberg eBook of Flatland\n\nlicence words\n*** START OF THE PROJECT GUTENBERG EBOOK FLATLAND ***\n\nChapter 1\nIt was a flat world.\n\n*** END OF THE PROJECT GUTENBERG EBOOK FLATLAND ***\nmore licence\n";
        let cut = strip_gutenberg(book);
        assert!(cut.contains("It was a flat world."));
        assert!(!cut.to_lowercase().contains("gutenberg"));
        assert!(!cut.contains("licence"));
        let old = "header\n*** START OF THIS PROJECT GUTENBERG EBOOK X ***\nbody text\nEnd of the Project Gutenberg EBook of X\nlicence\n";
        assert_eq!(strip_gutenberg(old).trim(), "body text");
        assert_eq!(strip_gutenberg("no markers here"), "no markers here");
    }
}
