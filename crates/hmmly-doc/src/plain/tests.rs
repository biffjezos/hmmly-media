use super::*;

#[test]
fn the_bytes_decide_before_the_declared_type() {
    use DocumentType::{Html, Pdf, Text};
    for (bytes, declared, expected) in [
        (&b"%PDF-1.7"[..], "text/plain", Some(Pdf)),
        (b"x", "Application/PDF; q=1", Some(Pdf)),
        (b"\xef\xbb\xbf  <!DOCTYPE html>", "", Some(Html)),
        (b"<x><body >", "application/octet-stream", Some(Html)),
        (b"x", "application/xhtml+xml", Some(Html)),
        (b"<bodyguard>", "", Some(Text)),
        (b"a\0b", "text/plain", None),
        (b"hello", "application/json", Some(Text)),
        (b"hello", "text/markdown; charset=utf-8", Some(Text)),
        (b"hello", "image/png", None),
    ] {
        assert_eq!(detect_type(bytes, declared), expected, "{declared}");
    }
}

#[test]
fn text_keeps_its_lines() {
    let text = "one two three  \r\n\r  four\t\nabcdefghij k";
    assert_eq!(
        wrap_text(text, 7),
        "one two\nthree\n\n  four\nabcdefghij\nk"
    );
    assert_eq!(wrap_text("a b c", 0), "a b c");
    assert_eq!(wrap_text("äöü äöü", 7), "äöü äöü");
}

#[cfg(feature = "document")]
#[test]
fn extracted_text_becomes_paragraphs() {
    let text = "  One\ntwo\u{a0} three \r\n \t\r\n\n\n Four  five\n\n  ";
    assert_eq!(paragraphs(text, 0), "One two three\n\nFour five");
    assert_eq!(paragraphs(text, 8), "One two\nthree\n\nFour\nfive");
    assert_eq!(paragraphs(" \n ", 8), "");
}

#[test]
fn only_plain_utf8_text_is_taken() {
    let take = |bytes: &[u8], declared| plain_text(bytes, declared, 0);
    assert_eq!(
        take(b"hello \r\n", "text/plain").as_deref(),
        Some("hello\n")
    );
    assert_eq!(
        take(b"\xef\xbb\xbfhi", "Text/Plain; charset=\"UTF-8\"").as_deref(),
        Some("hi")
    );
    for (bytes, declared) in [
        (&b"hello"[..], "text/html"),
        (b"hello", "text/plainer"),
        (b" <html>x</html>", "text/plain"),
        (b"%PDF-1.4", "text/plain"),
        (b"hello", "text/plain; charset=iso-8859-1"),
        (b"\xff", "text/plain"),
        (b"   \n ", "text/plain"),
    ] {
        assert_eq!(take(bytes, declared), None, "{declared}");
    }
}

/// Only a first `charset=` that says UTF-8 and nothing else is taken.
#[test]
fn other_charset_values_are_refused() {
    for value in [
        "",
        " ",
        "utf-8 x",
        "utf-8charset=a",
        ";charset=utf-8",
        "latin1",
    ] {
        let content_type = format!("text/plain; charset={value}");
        assert_eq!(plain_text(b"a", &content_type, 0), None, "{content_type}");
    }
    let quoted = plain_text(b"a", "text/plain; Charset=\"UTF8\" ; x=1", 0);
    assert_eq!(quoted.as_deref(), Some("a"));
}
