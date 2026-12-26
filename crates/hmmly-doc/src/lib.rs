//! Documents as plain training text: [`plain`] tells what some bytes are and
//! prepares plain UTF-8 text; `document_text` (feature `document`) reads a
//! whole document, a PDF file, a web page or text in any character set.
//!
//! The input is untrusted. No page or PDF file is refused for its size or
//! shape, and nothing walks a page's tree recursively, so a deep tree cannot
//! overflow the stack. What can still go wrong with a crafted or huge document:
//!
//! - memory runs out, which aborts the process;
//! - the parser needs quadratic time for deeply nested blocks (seconds at
//!   30 000, most of a minute at 100 000) and for a tag with very many
//!   attributes, and the extraction for long runs of line breaks between
//!   nested elements (over a minute at 30 000);
//! - a PDF file can take any amount of time, see the limits behind `PdfError`.
//!
//! So read untrusted documents in a worker that is stopped after a time limit,
//! never on a server or on the thread of a page.

#[cfg(all(test, feature = "document"))]
mod content_tests;
#[cfg(feature = "document")]
mod document;
#[cfg(feature = "document")]
mod pdf;
pub mod plain;
#[cfg(feature = "document")]
mod text;

#[cfg(feature = "document")]
pub use document::{DocumentError, document_text};
#[cfg(feature = "document")]
pub use pdf::{ENCODING_RS_NOTICE, PdfError};
