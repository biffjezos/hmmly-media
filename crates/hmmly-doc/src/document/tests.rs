use super::*;

#[test]
fn text_is_read_in_its_character_set() {
    let cases: [(&str, &[u8], &str); 10] = [
        ("text/plain", b"\xef\xbb\xbfa\xc3\xa9", "a\u{e9}"),
        (
            "text/plain; charset=\"ISO-8859-1\"",
            b"a\xe9\x80",
            "a\u{e9}\u{20ac}",
        ),
        ("text/plain; CHARSET=Shift_JIS", b"\x82\xa0", "\u{3042}"),
        ("text/plain; charset=utf-16le", b"\xff\xfea\x00", "a"),
        ("text/plain; charset=utf-16be", b"a", "\u{fffd}"),
        ("text/plain; charset=unknown", b"a\xff", "a\u{fffd}"),
        ("text/plain; charset=iso-2022-kr", b"ab", "ab"),
        ("text/plain; charset=; charset=koi8-r", b"\xc1", "\u{430}"),
        ("text/plain; charset=koi8-r x=1", b"\xc1", "\u{430}"),
        ("text/plain; charset= koi8-r", b"\xc1", "\u{fffd}"),
    ];
    for (content_type, bytes, expected) in cases {
        assert_eq!(decode(bytes, content_type), expected, "{content_type}");
    }
}

#[test]
fn text_keeps_its_lines() {
    let text = document_text(b"one two  \r\n\r\nthree", "text/plain", 3);
    assert_eq!(text.as_deref(), Ok("one\ntwo\n\nthree"));
}

#[test]
fn a_page_gives_its_content_or_all_of_itself() {
    let page = b"<html><body><p>caf\xe9</p><p>two</p></body></html>";
    let text = document_text(page, "text/html; charset=windows-1252", 0);
    assert_eq!(text.as_deref(), Ok("caf\u{e9}\n\ntwo"));
}

#[test]
fn what_cannot_be_read_says_why() {
    let message = |bytes: &[u8], content_type| {
        document_text(bytes, content_type, 0)
            .unwrap_err()
            .to_string()
    };
    assert_eq!(
        message(b"\x00", "Image/PNG; a=b"),
        "unsupported type (Image/PNG)"
    );
    assert_eq!(message(b"\x00", ""), "unsupported type");
    assert_eq!(message(b" \n ", "text/plain"), "no text found");
    assert_eq!(message(b"<html><body></body></html>", ""), "no text found");
    assert_eq!(message(b"%PDF-1.7 broken", ""), "the PDF could not be read");
}
