//! The main content of documents, and [`plain`] training text.
//!
//! The input is untrusted. The extraction library walks the page's tree
//! recursively, and a stack overflow aborts the process, so a page is first
//! parsed on its own and refused when its tree is too deep or too large.

use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};

use html5ever::tendril::TendrilSink;
use html5ever::{ParseOpts, parse_document};
use markup5ever_rcdom::{Handle, NodeData, RcDom};
use url::Url;

#[cfg(feature = "pdf")]
pub mod pdf;
pub mod plain;
mod text;

pub use text::html_to_text;

/// Largest page accepted, in bytes. The parser needs quadratic time for a tag
/// with very many attributes; at this size the worst page takes minutes, so run
/// untrusted pages off any thread that must stay responsive.
pub const MAX_HTML_BYTES: usize = 1024 * 1024;
/// Most elements nested inside one another.
pub const MAX_DEPTH: usize = 512;
/// Most nodes in a page's tree.
pub const MAX_NODES: usize = 100_000;

/// Highest [`HtmlLimits::max_bytes`].
pub const HTML_BYTES_CEILING: usize = 64 * 1024 * 1024;
/// Highest [`HtmlLimits::max_nodes`].
pub const NODES_CEILING: usize = 4_000_000;

/// Fewest and most bytes parsed between two checks of the tree.
const CHUNK: usize = 4096;
const MAX_CHUNK: usize = 64 * CHUNK;

/// How large a page [`html_to_text`] accepts. The default is
/// [`MAX_HTML_BYTES`] and [`MAX_NODES`]; whole books need more.
///
/// The parser needs quadratic time for a tag with very many attributes: a
/// crafted page of 2 MiB takes over a minute, and a larger one far longer.
/// Raise a limit only where the call runs in a worker that is stopped after a
/// time limit, never on a server or on the thread of a page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HtmlLimits {
    /// Most bytes, at most [`HTML_BYTES_CEILING`].
    pub max_bytes: usize,
    /// Most nodes in the page's tree, at most [`NODES_CEILING`].
    pub max_nodes: usize,
}

impl Default for HtmlLimits {
    fn default() -> Self {
        Self {
            max_bytes: MAX_HTML_BYTES,
            max_nodes: MAX_NODES,
        }
    }
}

/// Why a page gave no content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocError {
    /// More than [`MAX_HTML_BYTES`].
    TooLarge,
    /// Nested deeper than [`MAX_DEPTH`].
    TooDeep,
    /// More than [`MAX_NODES`] nodes.
    TooManyNodes,
    /// A limit above its ceiling.
    Limits,
    /// The page's address is not a URL.
    BadUrl,
    /// No main content was found.
    NoContent,
    /// The page could not be processed.
    Failed,
}

impl fmt::Display for DocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::TooLarge => "the page is too large",
            Self::TooDeep => "the page is nested too deeply",
            Self::TooManyNodes => "the page has too many elements",
            Self::Limits => "a page limit is above its ceiling",
            Self::BadUrl => "the page address is not a URL",
            Self::NoContent => "no main content found",
            Self::Failed => "the page could not be processed",
        })
    }
}

impl std::error::Error for DocError {}

/// Refuse a tree that is too deep or too large, else return its size. Does not
/// recurse.
fn check_tree(document: &Handle, max_nodes: usize) -> Result<usize, DocError> {
    let mut pending = vec![(document.clone(), 0_usize)];
    let mut nodes = 0_usize;
    while let Some((node, parent_depth)) = pending.pop() {
        nodes += 1;
        if nodes > max_nodes {
            return Err(DocError::TooManyNodes);
        }
        let mut depth = parent_depth;
        if let NodeData::Element {
            template_contents, ..
        } = &node.data
        {
            depth += 1;
            if depth > MAX_DEPTH {
                return Err(DocError::TooDeep);
            }
            if let Some(contents) = template_contents.borrow().as_ref() {
                pending.push((contents.clone(), depth));
            }
        }
        for child in node.children.borrow().iter() {
            pending.push((child.clone(), depth));
        }
    }
    Ok(nodes)
}

/// Parse `html` as the extraction library will, checking its size and the tree
/// as it grows.
fn parse_bounded(html: &str, limits: HtmlLimits) -> Result<RcDom, DocError> {
    if limits.max_bytes > HTML_BYTES_CEILING || limits.max_nodes > NODES_CEILING {
        return Err(DocError::Limits);
    }
    if html.len() > limits.max_bytes {
        return Err(DocError::TooLarge);
    }
    // The parser drops this mark at the start of a chunk; without it, how the
    // text is cut cannot change the tree.
    let html = html.replace('\u{feff}', "");
    let mut parser = parse_document(RcDom::default(), ParseOpts::default());
    let mut rest = html.as_str();
    // A large tree is checked less often, so that checking stays cheap.
    let mut step = CHUNK;
    while !rest.is_empty() {
        let mut end = rest.len().min(step);
        while !rest.is_char_boundary(end) {
            end -= 1;
        }
        let (chunk, tail) = rest.split_at(end);
        parser.process(chunk.into());
        let nodes = check_tree(&parser.tokenizer.sink.sink.document, limits.max_nodes)?;
        step = nodes.clamp(CHUNK, MAX_CHUNK);
        rest = tail;
    }
    let dom = parser.finish();
    check_tree(&dom.document, limits.max_nodes)?;
    Ok(dom)
}

/// The main content of a web page as HTML, without navigation, sidebars,
/// footers and the like. `url` is the address the page came from; relative
/// links are resolved against it.
///
/// # Errors
///
/// See [`DocError`].
pub fn main_content_html(html: &str, url: &str) -> Result<String, DocError> {
    if html.len() > MAX_HTML_BYTES {
        return Err(DocError::TooLarge);
    }
    let url = Url::parse(url).map_err(|_| DocError::BadUrl)?;
    // The same text as was checked.
    let html = html.replace('\u{feff}', "");
    let product = catch_unwind(AssertUnwindSafe(|| {
        parse_bounded(&html, HtmlLimits::default())?;
        readability::extractor::extract(&mut html.as_bytes(), &url).map_err(|_| DocError::Failed)
    }))
    .map_err(|_| DocError::Failed)??;
    if product.text.trim().is_empty() {
        return Err(DocError::NoContent);
    }
    Ok(product.content)
}
