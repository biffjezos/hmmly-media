//! Outputs of the two implementations this one replaces, for the same text and
//! width.

use hmmly_doc::plain::plain_text;

#[test]
fn plain_text_matches_the_preparation_it_replaces() {
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("plain-text-parity.json")).unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let text = case["text"].as_str().unwrap();
        let width = usize::try_from(case["width"].as_u64().unwrap()).unwrap();
        let got = plain_text(text.as_bytes(), "text/plain; charset=utf-8", width);
        assert_eq!(got.as_deref(), case["expected"].as_str(), "width {width}");
    }
}
