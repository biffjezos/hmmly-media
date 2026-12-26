use super::*;

const LIST: &str = "\u{feff}---\r
type: URL-list   # a download job
sources:
  - url: \"https://example.org/a\"
    title: 'It''s a title'
    tags: [one, two]
    weight: 2.5
    description: >
      folded
      text

      second
  - https://example.org/b
  - title: no address
---
# comment

https://example.org/a
  https://example.org/c
";

#[test]
fn a_url_list_is_read() {
    let entries = parse_url_list(LIST).unwrap().unwrap();
    let urls: Vec<_> = entries.iter().map(|e| e.url.as_str()).collect();
    assert_eq!(
        urls,
        [
            "https://example.org/a",
            "https://example.org/b",
            "",
            "https://example.org/c"
        ]
    );
    let meta = &entries[0].meta;
    assert_eq!(meta.title.as_deref(), Some("It's a title"));
    assert_eq!(meta.tags, ["one", "two"]);
    assert_eq!(meta.weight, Some(2.5));
    assert_eq!(meta.description.as_deref(), Some("folded text\nsecond"));
    assert_eq!(entries[2].meta.title.as_deref(), Some("no address"));
}

#[test]
fn other_text_is_not_a_url_list() {
    for text in [
        "hello",
        "---\n---\n",
        "---\ntype: document\n---\n",
        "---\ntype: url-list\n",
        "--- x\ntype: url-list\n---\n",
    ] {
        assert_eq!(parse_url_list(text), Ok(None), "{text:?}");
    }
}

fn sample() -> Document {
    Document {
        title: "A \"name\"".into(),
        kind: "story".into(),
        url: "https://example.org/a".into(),
        meta: Meta {
            author: Some("Émile".into()),
            tags: vec!["x".into(), "y: z".into()],
            weight: Some(1.0),
            ..Meta::default()
        },
        text: "line 😀\n---\ntype: document\n---\nstill the text".into(),
    }
}

#[test]
fn a_saved_document_has_this_form() {
    let mut document = sample();
    document.text = "a😀".into();
    assert_eq!(
        format_document(&document),
        "---\ntype: document\nurl: \"https://example.org/a\"\ntitle: \"A \\\"name\\\"\"\n\
         kind: \"story\"\nauthor: \"Émile\"\nweight: 1\ntags:\n  - \"x\"\n  - \"y: z\"\n\
         length: 3\n---\na😀\n"
    );
}

#[test]
fn documents_come_back_as_written_even_in_a_bundle() {
    let mut second = sample();
    second.url = String::new();
    second.text = "other".into();
    let bundle = format_document(&sample()) + &format_document(&second);
    let read = parse_documents(&bundle).unwrap().unwrap();
    let mut first = sample();
    // A downloaded document's title that differs from its address is also a
    // list value.
    first.meta.title = Some(first.title.clone());
    assert_eq!(read, [first, second]);
}

#[test]
fn a_document_without_a_length_runs_to_the_end() {
    let read = parse_documents("---\ntype: document\n---\nbody\r\n")
        .unwrap()
        .unwrap();
    assert_eq!(read[0].text, "body");
    assert_eq!(parse_documents("plain"), Ok(None));
    let long = parse_documents("---\ntype: document\nlength: 99999\n---\nab")
        .unwrap()
        .unwrap();
    assert_eq!(long[0].text, "ab");
}

#[test]
fn limits_are_errors() {
    let mut deep = "---\ntype: url-list\n".to_owned();
    for level in 0..=MAX_DEPTH + 1 {
        deep.push_str(&" ".repeat(level));
        deep.push_str("a:\n");
    }
    deep.push_str("---\n");
    assert_eq!(parse_url_list(&deep), Err(DocfileError::TooDeep));
    let header = format!("---\n{}---\n", "a: b\n".repeat(MAX_HEADER_BYTES / 5 + 2));
    assert_eq!(parse_url_list(&header), Err(DocfileError::TooLarge));
}

#[test]
fn a_file_over_64_mib_is_read_whole() {
    let document = Document {
        title: "t".to_owned(),
        text: "a line of text\n".repeat(70_000),
        ..Document::default()
    };
    let file = format_document(&document).repeat(70);
    assert!(file.len() > 64 * 1024 * 1024);
    let read = parse_documents(&file).unwrap().unwrap();
    assert_eq!(read.len(), 70);
    assert_eq!(read[69].text, document.text);
    let list = format!(
        "---\ntype: url-list\n---\n{}",
        "https://example.org/a\n".repeat(3_200_000)
    );
    assert!(list.len() > 64 * 1024 * 1024);
    assert_eq!(parse_url_list(&list).unwrap().unwrap().len(), 1);
}
