//! PDF text, and files that would overflow the extraction library's stack. The
//! refused files are run on a 1 MiB stack, the size a browser gives.

#![cfg(feature = "pdf")]

use hmmly_doc::pdf::{PdfError, pdf_text};
use lopdf::{Dictionary, Document, Object, ObjectId, Stream, dictionary};

/// A one-page file whose page draws `content`; `change` alters it.
fn pdf(content: &str, change: impl FnOnce(&mut Document, ObjectId, ObjectId)) -> Vec<u8> {
    let mut document = Document::with_version("1.5");
    let font = document.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica",
    });
    let resources = document.add_object(dictionary! {
        "Font" => dictionary! { "F1" => font },
    });
    let body = document.add_object(Stream::new(Dictionary::new(), content.into()));
    let pages = document.new_object_id();
    let page = document.add_object(dictionary! {
        "Type" => "Page", "Parent" => pages, "Contents" => body,
    });
    document.objects.insert(
        pages,
        Object::Dictionary(dictionary! {
            "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1,
            "Resources" => resources,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        }),
    );
    let catalog = document.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
    document.trailer.set("Root", catalog);
    change(&mut document, font, resources);
    let mut bytes = Vec::new();
    document.save_to(&mut bytes).unwrap();
    bytes
}

const HELLO: &str = "BT /F1 12 Tf 72 720 Td (Hello from a PDF) Tj ET";

/// Add a form named `X` whose content draws it `times` times.
fn add_form(document: &mut Document, resources: ObjectId, content: &str) {
    let form = document.new_object_id();
    let own = dictionary! { "XObject" => dictionary! { "X" => form } };
    let dict = dictionary! { "Type" => "XObject", "Subtype" => "Form", "Resources" => own };
    document
        .objects
        .insert(form, Object::Stream(Stream::new(dict, content.into())));
    let resources = document.get_object_mut(resources).unwrap();
    let resources = resources.as_dict_mut().unwrap();
    resources.set("XObject", dictionary! { "X" => form });
}

fn on_small_stack(bytes: Vec<u8>) -> Result<String, PdfError> {
    std::thread::Builder::new()
        .stack_size(1 << 20)
        .spawn(move || pdf_text(&bytes))
        .unwrap()
        .join()
        .unwrap()
}

#[test]
fn text_is_extracted() {
    let text = on_small_stack(pdf(HELLO, |_, _, _| {})).unwrap();
    assert!(text.contains("Hello from a PDF"), "{text:?}");
}

#[test]
fn a_form_that_draws_itself_is_refused() {
    let bytes = pdf("/X Do", |d, _, resources| add_form(d, resources, "/X Do"));
    assert_eq!(on_small_stack(bytes), Err(PdfError::TooComplex));
}

#[test]
fn repeated_drawing_that_would_not_end_is_refused() {
    let many = "/X Do ".repeat(20_000);
    let bytes = pdf(&many, |d, _, resources| add_form(d, resources, " "));
    assert_eq!(on_small_stack(bytes), Err(PdfError::TooComplex));
}

/// Add `count` more pages like the first.
fn copy_page(document: &mut Document, count: usize) {
    let (_, first) = document.get_pages().into_iter().next().unwrap();
    let page = document.get_dictionary(first).unwrap().clone();
    let pages = page.get(b"Parent").unwrap().as_reference().unwrap();
    let copies: Vec<Object> = (0..count)
        .map(|_| document.add_object(page.clone()).into())
        .collect();
    let node = document
        .get_object_mut(pages)
        .unwrap()
        .as_dict_mut()
        .unwrap();
    node.set("Count", i64::try_from(count + 1).unwrap());
    let kids = node.get_mut(b"Kids").unwrap().as_array_mut().unwrap();
    kids.extend(copies);
}

#[test]
fn many_forms_spread_over_pages_are_read() {
    let content = format!("{HELLO} {}", "/X Do ".repeat(4_000));
    let bytes = pdf(&content, |d, _, resources| {
        add_form(d, resources, " ");
        copy_page(d, 3);
    });
    let text = on_small_stack(bytes).unwrap();
    assert_eq!(text.matches("Hello from a PDF").count(), 4);
}

#[test]
fn a_file_over_64_mib_is_read() {
    let bytes = pdf(HELLO, |d, _, _| {
        let filler = Stream::new(Dictionary::new(), vec![b' '; 65 << 20]);
        d.add_object(filler);
    });
    assert!(bytes.len() > 64 << 20);
    let text = on_small_stack(bytes).unwrap();
    assert!(text.contains("Hello from a PDF"), "{text:?}");
}

#[test]
fn a_looping_page_tree_is_refused() {
    let bytes = pdf(HELLO, |d, _, _| {
        let pages = d.catalog().unwrap().get(b"Pages").unwrap();
        let pages = pages.as_reference().unwrap();
        let node = d.get_object_mut(pages).unwrap().as_dict_mut().unwrap();
        node.set("Parent", pages);
        node.remove(b"Resources");
    });
    assert_eq!(on_small_stack(bytes), Err(PdfError::TooComplex));
}

/// The page with a stream under `key` of the font or its descriptor.
fn with_font_stream(key: &'static str, data: Vec<u8>) -> Vec<u8> {
    pdf(HELLO, move |d, font, _| {
        let mut stream = Stream::new(Dictionary::new(), data);
        stream.compress().unwrap();
        let stream = d.add_object(stream);
        let descriptor = d.add_object(dictionary! { "Type" => "FontDescriptor", key => stream });
        let font = d.get_object_mut(font).unwrap().as_dict_mut().unwrap();
        if key == "ToUnicode" {
            font.set(key, stream);
        } else {
            font.set("FontDescriptor", descriptor);
        }
    })
}

#[test]
fn deeply_nested_font_data_is_refused() {
    for key in ["ToUnicode", "FontFile"] {
        for open in ["[", "(", "<<", "{"] {
            let bytes = with_font_stream(key, open.repeat(100_000).into_bytes());
            assert_eq!(
                on_small_stack(bytes),
                Err(PdfError::TooComplex),
                "{key} {open}"
            );
        }
    }
}

#[test]
fn font_data_at_the_bracket_limit_does_not_overflow() {
    for key in ["ToUnicode", "FontFile"] {
        for open in ["[", "(", "{", "<</a "] {
            let bytes = with_font_stream(key, open.repeat(128).into_bytes());
            assert_ne!(
                on_small_stack(bytes),
                Err(PdfError::TooComplex),
                "{key} {open}"
            );
        }
    }
}

#[test]
fn many_closed_arrays_and_strings_are_not_nesting() {
    let data = "<0001> <0002> [<0041> <0042>] (name)\n".repeat(1000);
    let bytes = with_font_stream("ToUnicode", data.into_bytes());
    assert_ne!(on_small_stack(bytes), Err(PdfError::TooComplex));
}

#[test]
fn a_closing_bracket_in_a_comment_closes_nothing() {
    for level in ["[ %]\n", "[ (]) ", "( (\\) "] {
        let bytes = with_font_stream("ToUnicode", level.repeat(100_000).into_bytes());
        assert_eq!(on_small_stack(bytes), Err(PdfError::TooComplex), "{level}");
    }
}

#[test]
fn what_is_not_a_readable_pdf_is_an_error() {
    assert_eq!(pdf_text(b"hello"), Err(PdfError::Malformed));
    assert_eq!(pdf_text(&pdf(" ", |_, _, _| {})), Err(PdfError::NoText));
}
