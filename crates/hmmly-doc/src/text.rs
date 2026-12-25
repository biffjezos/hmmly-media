//! A whole web page as plain paragraphs.

use std::panic::{AssertUnwindSafe, catch_unwind};

use markup5ever_rcdom::{Handle, NodeData};

use crate::{DocError, HtmlLimits, parse_bounded, plain};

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
fn tag(node: &Handle) -> Option<&str> {
    match &node.data {
        NodeData::Element { name, .. } => Some(&name.local),
        _ => None,
    }
}

fn dropped(node: &Handle) -> bool {
    tag(node).is_some_and(|tag| DROPPED.contains(&tag))
}

/// Whether the node says it holds the page's content.
fn is_content(node: &Handle) -> bool {
    let NodeData::Element { name, attrs, .. } = &node.data else {
        return false;
    };
    matches!(&*name.local, "main" | "article")
        || attrs
            .borrow()
            .iter()
            .any(|a| &*a.name.local == "role" && &*a.value == "main")
}

/// The first element in document order that `wanted` accepts, outside dropped
/// ones. Does not recurse.
fn find(document: &Handle, wanted: impl Fn(&Handle) -> bool) -> Option<Handle> {
    let mut pending = vec![document.clone()];
    while let Some(node) = pending.pop() {
        if dropped(&node) {
            continue;
        }
        if wanted(&node) {
            return Some(node);
        }
        pending.extend(node.children.borrow().iter().rev().cloned());
    }
    None
}

/// The text below `root`, with line breaks where the layout has them. Does not
/// recurse.
fn collect(root: Handle) -> String {
    enum Step {
        Enter(Handle),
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
        if let NodeData::Text { contents } = &node.data {
            out.push_str(&contents.borrow());
            continue;
        }
        match tag(&node) {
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
        pending.extend(
            node.children
                .borrow()
                .iter()
                .rev()
                .cloned()
                .map(Step::Enter),
        );
    }
    out
}

/// The text of a page as [`plain::paragraphs`] broken to `width`: of its
/// `main` or `article` element or `role="main"` if it has one, else of its
/// body, without scripts, styles, navigation, forms and the like.
///
/// `limits` bounds the page; see [`HtmlLimits`] before raising them.
///
/// # Errors
///
/// [`DocError::Limits`], [`DocError::TooLarge`], [`DocError::TooDeep`], [`DocError::TooManyNodes`],
/// [`DocError::NoContent`] for a page without text, or [`DocError::Failed`].
pub fn html_to_text(html: &str, width: usize, limits: HtmlLimits) -> Result<String, DocError> {
    let text = catch_unwind(AssertUnwindSafe(|| {
        let dom = parse_bounded(html, limits)?;
        let root = find(&dom.document, is_content)
            .or_else(|| find(&dom.document, |node| tag(node) == Some("body")));
        Ok(root.map(collect).unwrap_or_default())
    }))
    .map_err(|_| DocError::Failed)??;
    let text = plain::paragraphs(&text, width);
    if text.is_empty() {
        return Err(DocError::NoContent);
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plain;
    use crate::{HTML_BYTES_CEILING, MAX_DEPTH, MAX_HTML_BYTES, NODES_CEILING};

    fn read(page: &str, width: usize) -> Result<String, DocError> {
        html_to_text(page, width, HtmlLimits::default())
    }

    #[test]
    fn a_page_becomes_paragraphs() {
        let page = "<html><head><title>no</title></head><body><nav><article>menu</article></nav>\
            <p>outside</p><div role=main><h1>Title</h1><p>one <b>two</b><br>three</p>\
            <script>code()</script><ul><li>a</li><li>b</li></ul></div></body></html>";
        assert_eq!(read(page, 0).unwrap(), "Title\n\none two three\n\na\n\nb");
    }

    #[test]
    fn without_a_content_element_the_body_is_read() {
        let page = "<p>one two</p><footer>no</footer><table><tr><td>x</td><td>y</td></tr></table>";
        assert_eq!(read(page, 3).unwrap(), "one\ntwo\n\nxy");
    }

    #[test]
    fn pages_outside_the_bounds_or_without_text_are_refused() {
        assert_eq!(read("<nav>x</nav>", 0), Err(DocError::NoContent));
        let deep = "<div>".repeat(MAX_DEPTH + 1);
        assert_eq!(read(&deep, 0), Err(DocError::TooDeep));
        let large = " ".repeat(MAX_HTML_BYTES + 1);
        assert_eq!(read(&large, 0), Err(DocError::TooLarge));
    }

    #[test]
    fn a_line_of_no_break_spaces_ends_a_paragraph() {
        assert_eq!(read("a<br>&nbsp;<br>link", 0).unwrap(), "a\n\nlink");
        assert_eq!(plain::paragraphs("a\n \u{a0}\t\nb c", 0), "a\n\nb c");
    }

    #[test]
    fn limits_can_be_raised_up_to_their_ceilings() {
        let book = "<p>a <i>b</i> c</p>".repeat(100_000);
        assert_eq!(read(&book, 0), Err(DocError::TooLarge));
        let mut limits = HtmlLimits {
            max_bytes: book.len(),
            ..HtmlLimits::default()
        };
        assert_eq!(html_to_text(&book, 0, limits), Err(DocError::TooManyNodes));
        limits.max_nodes = 600_000;
        let text = html_to_text(&book, 0, limits).unwrap();
        assert_eq!(text.split("\n\n").count(), 100_000);
        for above in [
            HtmlLimits {
                max_bytes: HTML_BYTES_CEILING + 1,
                ..limits
            },
            HtmlLimits {
                max_nodes: NODES_CEILING + 1,
                ..limits
            },
        ] {
            assert_eq!(html_to_text("<p>x</p>", 0, above), Err(DocError::Limits));
        }
    }
}
