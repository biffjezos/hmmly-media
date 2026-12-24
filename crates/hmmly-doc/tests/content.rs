//! Extraction, and refusal of pages that would exhaust the stack. Every call
//! runs on a 2 MiB thread.

use std::fmt::Write;

use hmmly_doc::{DocError, MAX_DEPTH, MAX_HTML_BYTES, main_content_html};

const URL: &str = "https://example.org/page";

fn extract(html: String) -> Result<String, DocError> {
    std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(move || main_content_html(&html, URL))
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
         <article><h1>The Cave</h1><p>{p}</p><p>{p}</p><p>{p}</p><p>{p}</p></article>\
         <footer>COPYRIGHT FOOTER TEXT</footer></body></html>",
        p = paragraph.repeat(3)
    );
    let content = extract(html).unwrap();
    assert!(content.contains("allegory of the cave"));
    for chrome in ["SIDEBARMENU", "ADVERTISEMENT", "COPYRIGHT FOOTER"] {
        assert!(!content.contains(chrome), "got: {content}");
    }
}

/// `count` nested `tag`s around some text.
fn nested(tag: &str, count: usize, closed: bool) -> String {
    let mut html = format!("<{tag}>").repeat(count);
    html.push_str("some words of text, enough to count as a paragraph of content");
    if closed {
        html += &format!("</{tag}>").repeat(count);
    }
    html
}

#[test]
fn the_deepest_accepted_page_does_not_overflow() {
    // `html` and `body` are two of the levels.
    for tag in ["div", "b", "ul", "span", "table><tbody><tr><td"] {
        let levels = tag.matches('<').count() + 1;
        let html = nested(tag, (MAX_DEPTH - 2) / levels, false);
        let result = extract(html);
        assert_ne!(result, Err(DocError::TooDeep), "{tag}");
    }
}

#[test]
fn deeper_pages_are_refused() {
    for tag in ["div", "b", "i", "span", "ul"] {
        for closed in [true, false] {
            for count in [MAX_DEPTH - 1, 5_000, 50_000] {
                let result = extract(nested(tag, count, closed));
                assert_eq!(result, Err(DocError::TooDeep), "{tag} {closed} {count}");
            }
        }
    }
    let templates = nested("template", 5_000, false);
    assert_eq!(extract(templates), Err(DocError::TooDeep));
}

#[test]
fn text_that_looks_like_markup_cannot_hide_later_tags() {
    for prefix in [
        "<script>\"<!--\"</script>",
        "<style>/*<!--*/</style>",
        "<textarea><!--</textarea>",
        "<svg><style></style></svg>",
        "<div></b></p></span>",
    ] {
        let html = format!("{prefix}{}", nested("div", 5_000, false));
        assert_eq!(extract(html), Err(DocError::TooDeep), "{prefix}");
    }
}

#[test]
fn reopened_formatting_elements_are_counted() {
    // Unclosed formatting elements come back inside every later paragraph.
    let mut open = String::new();
    for i in 0..400 {
        write!(open, "<b id=a{i}>").unwrap();
    }
    let deeper = format!("<p>{open}</p><p>{}x", "<div>".repeat(200));
    assert_eq!(extract(deeper), Err(DocError::TooDeep));
    let many = format!("<p>{open}</p>{}", "<p>x</p>".repeat(2_000));
    assert_eq!(extract(many), Err(DocError::TooManyNodes));
}

#[test]
fn other_refusals() {
    let flat = "<p>x</p>".repeat(60_000);
    assert_eq!(extract(flat), Err(DocError::TooManyNodes));
    let large = "a".repeat(MAX_HTML_BYTES + 1);
    assert_eq!(extract(large), Err(DocError::TooLarge));
    assert_eq!(extract(String::new()), Err(DocError::NoContent));
    assert_eq!(
        main_content_html("<p>x</p>", "not a url"),
        Err(DocError::BadUrl)
    );
}

#[test]
fn a_byte_order_mark_cannot_split_the_check_from_the_extraction() {
    let html = format!(
        "{}{}",
        "\u{feff}".repeat(3_000),
        nested("div", 5_000, false)
    );
    assert_eq!(extract(html), Err(DocError::TooDeep));
}
