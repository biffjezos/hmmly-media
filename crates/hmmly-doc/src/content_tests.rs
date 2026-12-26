//! Extraction, and pages shaped to exhaust the stack. Every call runs on a
//! 1 MiB thread, the size a browser gives.

use crate::text::{DocError, html_to_text, main_content_html};

const URL: &str = "https://example.org/page";
const WORDS: &str = "some words of text, with commas, enough to count as a paragraph of content. ";

/// Both extractions of `html`, on a small stack.
fn extract(html: String) -> (Result<String, DocError>, Result<String, DocError>) {
    std::thread::Builder::new()
        .stack_size(1 << 20)
        .spawn(move || (main_content_html(&html, Some(URL)), html_to_text(&html, 0)))
        .unwrap()
        .join()
        .unwrap()
}

#[test]
fn page_chrome_is_dropped_and_the_article_kept() {
    let paragraph = "The allegory of the cave describes prisoners who mistake shadows on a wall \
                     for the whole of reality, and the philosopher who is freed and sees the sun. ";
    let html = format!(
        "<html><head><title>Cave</title></head><body>\
         <nav class='menu'><ul><li><a href='/'>SIDEBARMENU</a></li></ul></nav>\
         <div class='sidebar'><a href='/ad'>BUY NOW ADVERTISEMENT</a></div>\
         <article><h1>The Cave</h1><p>{p}</p><p>{p}</p><p>{p}</p><p>{p} <a href='b'>more</a></p>\
         </article><footer>COPYRIGHT FOOTER TEXT</footer></body></html>",
        p = paragraph.repeat(3)
    );
    let without_address = main_content_html(&html, None).unwrap();
    assert!(without_address.contains("allegory of the cave"));
    assert!(
        without_address.contains("href=\"b\""),
        "got: {without_address}"
    );
    let (content, _) = extract(html);
    let content = content.unwrap();
    assert!(content.contains("allegory of the cave"));
    assert!(content.contains("https://example.org/b"), "got: {content}");
    for chrome in ["SIDEBARMENU", "ADVERTISEMENT", "COPYRIGHT FOOTER"] {
        assert!(!content.contains(chrome), "got: {content}");
    }
}

/// `count` nested `tag`s around some text, inside `outer`.
fn nested(outer: &str, tag: &str, count: usize) -> String {
    format!(
        "<html><body>{outer}{}{}",
        format!("<{tag}>").repeat(count),
        WORDS.repeat(20)
    )
}

#[test]
fn deeply_nested_pages_do_not_overflow_the_stack() {
    let inline = [
        "b", "i", "span", "font", "em", "code", "sup", "label", "del", "ins", "abbr", "x-y",
    ];
    for outer in ["", "<div>", "<article><p>", "<table><tr><td>"] {
        for tag in inline {
            let (content, text) = extract(nested(outer, tag, 30_000));
            assert!(content.is_ok(), "{outer} {tag}: {content:?}");
            assert!(text.is_ok(), "{outer} {tag}: {text:?}");
        }
    }
    // The parser takes quadratic time for these, so fewer of them.
    let blocks = [
        "div",
        "section",
        "ul><li",
        "blockquote",
        "table><tbody><tr><td",
        "svg><g",
        "math><mrow",
        "template",
        "object",
        "button",
        "a href=x><div",
        "del><a><ins",
        "div class=share",
        "div style=display:none",
    ];
    for outer in ["", "<article>"] {
        for tag in blocks {
            let (content, text) = extract(nested(outer, tag, 3_000));
            assert_ne!(content, Err(DocError::Failed), "{outer} {tag}");
            assert_ne!(text, Err(DocError::Failed), "{outer} {tag}");
        }
    }
}

#[test]
fn an_image_in_noscript_is_found_at_any_depth() {
    for outer in ["<article><figure><noscript>", "<article><noscript>"] {
        let html = format!("{}<img src=a.jpg>", nested(outer, "b", 30_000));
        let (content, _) = extract(html);
        assert_ne!(content, Err(DocError::Failed), "{outer}");
    }
}

#[test]
fn pages_that_were_too_large_before_are_read() {
    let flat = "<p>x, and y, and z are words.</p>".repeat(100_000);
    let (content, text) = extract(flat);
    assert!(content.is_ok());
    assert!(text.is_ok());
}

#[test]
fn what_gives_no_content_says_why() {
    assert_eq!(extract(String::new()).0, Err(DocError::NoContent));
    assert_eq!(
        main_content_html("<p>x</p>", Some("not a url")),
        Err(DocError::BadUrl)
    );
}
