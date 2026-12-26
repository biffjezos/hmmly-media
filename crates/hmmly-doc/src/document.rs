//! A whole document as plain training text.

use std::fmt;

use encoding_rs::{Encoding, UTF_8};

use crate::pdf::{PdfError, pdf_text};
use crate::plain::{self, DocumentType};
use crate::text::{DocError, html_to_text, main_content_html};

/// Why a document gave no text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DocumentError {
    /// Not a kind of document that can be read. Holds the declared media type,
    /// which may be empty.
    Unsupported(String),
    /// The PDF file gave no text.
    Pdf(PdfError),
    /// There is no text in it.
    NoText,
    /// The page could not be processed.
    Failed,
}

impl fmt::Display for DocumentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(kind) if kind.is_empty() => f.write_str("unsupported type"),
            Self::Unsupported(kind) => write!(f, "unsupported type ({kind})"),
            Self::Pdf(error) => error.fmt(f),
            Self::NoText => f.write_str("no text found"),
            Self::Failed => f.write_str("the page could not be processed"),
        }
    }
}

impl std::error::Error for DocumentError {}

/// The plain text of a document, with lines broken to `width` characters (0
/// leaves them as they are). `content_type` is what a server or the browser
/// said about `bytes`, or empty.
///
/// A PDF file and a web page become paragraphs: of a page its main content, or
/// all of it where none is found. Text keeps its lines. Pages and text are read
/// in the character set `content_type` names, as a browser's `TextDecoder`
/// reads it, and as UTF-8 if it names none that is known.
///
/// # Errors
///
/// See [`DocumentError`]; a document with only white space has no text.
pub fn document_text(
    bytes: &[u8],
    content_type: &str,
    width: usize,
) -> Result<String, DocumentError> {
    let Some(kind) = plain::detect_type(bytes, content_type) else {
        let declared = content_type.split(';').next().unwrap_or_default().trim();
        return Err(DocumentError::Unsupported(declared.to_owned()));
    };
    let text = match kind {
        DocumentType::Pdf => {
            plain::paragraphs(&pdf_text(bytes).map_err(DocumentError::Pdf)?, width)
        }
        DocumentType::Html => {
            let markup = decode(bytes, content_type);
            let content = main_content_html(&markup, None).unwrap_or(markup);
            html_to_text(&content, width).map_err(|error| match error {
                DocError::NoContent => DocumentError::NoText,
                _ => DocumentError::Failed,
            })?
        }
        DocumentType::Text => plain::wrap_text(&decode(bytes, content_type), width),
    };
    if text.chars().all(|c| c.is_whitespace() || c == '\u{feff}') {
        return Err(DocumentError::NoText);
    }
    Ok(text)
}

/// The value of the first `charset=` parameter that has one, without quotes.
fn charset(content_type: &str) -> Option<String> {
    let lower = content_type.to_ascii_lowercase();
    lower.match_indices("charset=").find_map(|(at, found)| {
        let value = lower[at + found.len()..]
            .split(|c: char| c == ';' || c.is_whitespace())
            .next()?;
        (!value.is_empty()).then(|| value.replace(['"', '\''], ""))
    })
}

/// `bytes` in the character set of `content_type`, else UTF-8. A byte order mark
/// of that set is dropped, and what is not valid becomes U+FFFD.
fn decode(bytes: &[u8], content_type: &str) -> String {
    let encoding = charset(content_type)
        .and_then(|label| Encoding::for_label_no_replacement(label.as_bytes()))
        .unwrap_or(UTF_8);
    encoding.decode_with_bom_removal(bytes).0.into_owned()
}

#[cfg(test)]
mod tests;
