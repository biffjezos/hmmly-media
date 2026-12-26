//! The main content of documents, and [`plain`] training text.
//!
//! The input is untrusted. No page is refused for its size or shape, and
//! nothing walks a page's tree recursively, so a deep tree cannot overflow the
//! stack. What can still go wrong with a crafted or huge page:
//!
//! - memory runs out, which aborts the process;
//! - the parser needs quadratic time for deeply nested blocks (seconds at
//!   30 000, most of a minute at 100 000) and for a tag with very many
//!   attributes, and the extraction for long runs of line breaks between
//!   nested elements (over a minute at 30 000).
//!
//! So run untrusted pages in a worker that is stopped after a time limit, never
//! on a server or on the thread of a page.

use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};

use dom_smoothie::{Readability, ReadabilityError};

#[cfg(feature = "pdf")]
pub mod pdf;
pub mod plain;
mod text;

pub use text::html_to_text;

/// Why a page gave no content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocError {
    /// The page's address was given and is not an absolute URL.
    BadUrl,
    /// No main content was found.
    NoContent,
    /// The page could not be processed.
    Failed,
}

impl fmt::Display for DocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::BadUrl => "the page address is not a URL",
            Self::NoContent => "no main content found",
            Self::Failed => "the page could not be processed",
        })
    }
}

impl std::error::Error for DocError {}

/// The main content of a web page as HTML, without navigation, sidebars,
/// footers and the like. `url` is the address the page came from, against which
/// relative links are resolved; without one, as for an uploaded file, they stay
/// as they are.
///
/// # Errors
///
/// See [`DocError`].
pub fn main_content_html(html: &str, url: Option<&str>) -> Result<String, DocError> {
    let article = catch_unwind(AssertUnwindSafe(|| {
        let mut page = Readability::new(html, url, None)?;
        page.parse()
    }))
    .map_err(|_| DocError::Failed)?
    .map_err(|error| match error {
        ReadabilityError::BadDocumentURL => DocError::BadUrl,
        ReadabilityError::GrabFailed => DocError::NoContent,
        ReadabilityError::TooManyElements(..) => DocError::Failed,
    })?;
    if article.text_content.trim().is_empty() {
        return Err(DocError::NoContent);
    }
    Ok(article.content.to_string())
}
