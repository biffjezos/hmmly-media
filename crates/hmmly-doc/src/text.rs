//! A web page as plain paragraphs.

use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};

use dom_query::{Document, NodeData, NodeRef};
use dom_smoothie::{Readability, ReadabilityError};

use crate::plain;

/// Why a page gave no content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DocError {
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
pub(crate) fn main_content_html(html: &str, url: Option<&str>) -> Result<String, DocError> {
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

/// Elements whose content is not text of the page.
const DROPPED: [&str; 14] = [
    "aside", "button", "canvas", "footer", "form", "head", "iframe", "nav", "noscript", "script",
    "select", "style", "svg", "template",
];
/// Elements that start and end a paragraph.
const BLOCKS: [&str; 26] = [
    "address",
    "article",
    "blockquote",
    "dd",
    "div",
    "dl",
    "dt",
    "fieldset",
    "figcaption",
    "figure",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "hr",
    "li",
    "main",
    "ol",
    "p",
    "pre",
    "section",
    "table",
    "tr",
    "ul",
];

/// The tag of an element.
fn tag(node: &NodeRef) -> Option<String> {
    node.qual_name_ref().map(|name| name.local.to_string())
}

fn dropped(node: &NodeRef) -> bool {
    node.qual_name_ref()
        .is_some_and(|name| DROPPED.contains(&&*name.local))
}

/// Whether the node says it holds the page's content.
fn is_content(node: &NodeRef) -> bool {
    tag(node).is_some_and(|tag| {
        tag == "main" || tag == "article" || node.attr("role").is_some_and(|r| &*r == "main")
    })
}

/// The first element in document order that `wanted` accepts, outside dropped
/// ones. Does not recurse.
fn find(root: NodeRef<'_>, wanted: impl Fn(&NodeRef) -> bool) -> Option<NodeRef<'_>> {
    let mut pending = vec![root];
    while let Some(node) = pending.pop() {
        if dropped(&node) {
            continue;
        }
        if wanted(&node) {
            return Some(node);
        }
        pending.extend(node.children_it(true));
    }
    None
}

/// The text below `root`, with line breaks where the layout has them. Does not
/// recurse.
fn collect(root: NodeRef) -> String {
    enum Step<'a> {
        Enter(NodeRef<'a>),
        EndBlock,
    }
    let mut out = String::new();
    let mut pending = vec![Step::Enter(root)];
    while let Some(step) = pending.pop() {
        let Step::Enter(node) = step else {
            out.push_str("\n\n");
            continue;
        };
        if dropped(&node) {
            continue;
        }
        if node.is_text() {
            node.query(|data| {
                if let NodeData::Text { contents } = &data.data {
                    out.push_str(contents);
                }
            });
            continue;
        }
        match tag(&node).as_deref() {
            Some("br") => {
                out.push('\n');
                continue;
            }
            Some(tag) if BLOCKS.contains(&tag) => {
                out.push_str("\n\n");
                pending.push(Step::EndBlock);
            }
            _ => {}
        }
        pending.extend(node.children_it(true).map(Step::Enter));
    }
    out
}

/// The text of a page as [`plain::paragraphs`] broken to `width`: of its
/// `main` or `article` element or `role="main"` if it has one, else of its
/// body, without scripts, styles, navigation, forms and the like.
///
/// # Errors
///
/// [`DocError::NoContent`] for a page without text, or [`DocError::Failed`].
pub(crate) fn html_to_text(html: &str, width: usize) -> Result<String, DocError> {
    let text = catch_unwind(AssertUnwindSafe(|| {
        let page = Document::from(html);
        let root = find(page.root(), is_content)
            .or_else(|| find(page.root(), |node| tag(node).as_deref() == Some("body")));
        root.map(collect).unwrap_or_default()
    }))
    .map_err(|_| DocError::Failed)?;
    let text = plain::paragraphs(&text, width);
    if text.is_empty() {
        return Err(DocError::NoContent);
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_page_becomes_paragraphs() {
        let page = "<html><head><title>no</title></head><body><nav><article>menu</article></nav>\
            <p>outside</p><div role=main><h1>Title</h1><p>one <b>two</b><br>three</p>\
            <script>code()</script><ul><li>a</li><li>b</li></ul></div></body></html>";
        assert_eq!(
            html_to_text(page, 0).unwrap(),
            "Title\n\none two three\n\na\n\nb"
        );
    }

    #[test]
    fn without_a_content_element_the_body_is_read() {
        let page = "<p>one two</p><footer>no</footer><table><tr><td>x</td><td>y</td></tr></table>";
        assert_eq!(html_to_text(page, 3).unwrap(), "one\ntwo\n\nxy");
        assert_eq!(html_to_text("<nav>x</nav>", 0), Err(DocError::NoContent));
    }

    #[test]
    fn text_after_a_stray_end_tag_in_a_drawing_is_kept() {
        let page = "<p>before</p><svg></p><p>after</p>";
        assert_eq!(html_to_text(page, 0).unwrap(), "before\n\nafter");
    }

    #[test]
    fn a_line_of_no_break_spaces_ends_a_paragraph() {
        assert_eq!(html_to_text("a<br>&nbsp;<br>link", 0).unwrap(), "a\n\nlink");
        assert_eq!(plain::paragraphs("a\n \u{a0}\t\nb c", 0), "a\n\nb c");
    }

    #[test]
    fn a_large_page_is_read_whole() {
        let book = "<p>a <i>b</i> c</p>".repeat(200_000);
        let text = html_to_text(&book, 0).unwrap();
        assert_eq!(text.split("\n\n").count(), 200_000);
    }
}
