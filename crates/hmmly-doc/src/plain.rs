//! Plain training text: what kind of document some bytes are, and text with
//! its lines broken to a width. Widths count characters.
//!
//! The work is linear in the input, whose size the caller bounds.

/// The kind of a document.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocumentType {
    /// A PDF file.
    Pdf,
    /// A web page.
    Html,
    /// Text.
    Text,
}

/// Bytes looked at for the start of a page.
const HEAD_BYTES: usize = 2048;
/// Bytes looked at for binary content.
const SAMPLE_BYTES: usize = 4096;

/// What `bytes` are, or `None` for something that cannot be read. The bytes
/// decide first and the declared content type second: servers often label PDF
/// files and pages as `application/octet-stream`.
#[must_use]
pub fn detect_type(bytes: &[u8], content_type: &str) -> Option<DocumentType> {
    let declared = media_type(content_type);
    if bytes.starts_with(b"%PDF-") || declared == "application/pdf" {
        return Some(DocumentType::Pdf);
    }
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(HEAD_BYTES)])
        .trim_start_matches('\u{feff}')
        .trim_start()
        .to_lowercase();
    let looks_html = head.starts_with("<!doctype html")
        || head.starts_with("<html")
        || ["<head", "<body"].iter().any(|tag| {
            head.match_indices(tag).any(|(at, _)| {
                head[at + tag.len()..].starts_with(|c: char| c == '>' || c.is_whitespace())
            })
        });
    if declared == "text/html" || declared == "application/xhtml+xml" || looks_html {
        return Some(DocumentType::Html);
    }
    if bytes[..bytes.len().min(SAMPLE_BYTES)].contains(&0) {
        return None;
    }
    let text = matches!(
        declared.as_str(),
        "" | "application/octet-stream" | "application/json" | "application/xml"
    ) || declared.starts_with("text/");
    text.then_some(DocumentType::Text)
}

/// The type of a `Content-Type` value without its parameters, in lowercase.
pub(crate) fn media_type(content_type: &str) -> String {
    content_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
}

/// What follows each `charset=` of an ASCII-lowercased `Content-Type` value, up
/// to the next `;`.
pub(crate) fn charsets(content_type: &str) -> impl Iterator<Item = &str> {
    content_type
        .match_indices("charset=")
        .map(|(at, found)| &content_type[at + found.len()..])
        .map(|rest| rest.split(';').next().unwrap_or_default())
}

/// Break `line` at spaces so no piece is longer than `width` characters; a
/// single longer word stays whole. A `width` of 0 leaves the line alone.
fn wrap_line(line: &str, width: usize, out: &mut Vec<String>) {
    if width == 0 || line.chars().count() <= width {
        out.push(line.to_owned());
        return;
    }
    let mut current = String::new();
    let mut length = 0;
    for word in line.split(' ') {
        let size = word.chars().count();
        if current.is_empty() {
            word.clone_into(&mut current);
            length = size;
        } else if length + 1 + size > width {
            out.push(std::mem::replace(&mut current, word.to_owned()));
            length = size;
        } else {
            current.push(' ');
            current.push_str(word);
            length += 1 + size;
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
}

fn unify_line_ends(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

/// Text that keeps its line structure: line ends unified, trailing spaces and
/// tabs dropped, lines longer than `width` broken.
#[must_use]
pub(crate) fn wrap_text(text: &str, width: usize) -> String {
    let mut lines = Vec::new();
    for line in unify_line_ends(text).split('\n') {
        wrap_line(line.trim_end_matches([' ', '\t']), width, &mut lines);
    }
    lines.join("\n")
}

/// Extracted text as paragraphs: blank lines separate them, white space within
/// one is a single space, and their lines are broken to `width`.
#[cfg(feature = "document")]
#[must_use]
pub(crate) fn paragraphs(text: &str, width: usize) -> String {
    let text = unify_line_ends(text);
    let mut blocks = Vec::new();
    let mut words: Vec<&str> = Vec::new();
    // The empty line at the end closes the last paragraph.
    for line in text.split('\n').chain([""]) {
        if line
            .chars()
            .all(|c| matches!(c, ' ' | '\t' | '\u{b}' | '\u{c}' | '\u{a0}'))
        {
            if !words.is_empty() {
                let mut lines = Vec::new();
                wrap_line(&words.join(" "), width, &mut lines);
                blocks.push(lines.join("\n"));
                words.clear();
            }
        } else {
            words.extend(line.split_whitespace());
        }
    }
    blocks.join("\n\n")
}

/// Text with its lines kept and broken to `width`, for bytes that are certainly
/// plain UTF-8, so that they need no page to be read: `content_type` says `text/plain` with no other
/// character set, and the content does not open like a page or a PDF file.
/// `None` for anything else, and for text that is only white space.
#[must_use]
pub fn plain_text(bytes: &[u8], content_type: &str, width: usize) -> Option<String> {
    if media_type(content_type) != "text/plain" {
        return None;
    }
    let declared = content_type.to_ascii_lowercase();
    if let Some(value) = charsets(&declared).next() {
        let name = value.trim().trim_matches(['"', '\'']);
        if name != "utf-8" && name != "utf8" {
            return None;
        }
    }
    let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
    let first = bytes.iter().find(|b| !b.is_ascii_whitespace());
    if first == Some(&b'<') || bytes.starts_with(b"%PDF") {
        return None;
    }
    let text = wrap_text(std::str::from_utf8(bytes).ok()?, width);
    (!text.trim().is_empty()).then_some(text)
}

#[cfg(test)]
mod tests;
