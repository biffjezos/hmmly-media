//! The text of a PDF file.
//!
//! The extraction library recurses without a limit in several places, and a
//! stack overflow aborts the process. So the file is first loaded on its own,
//! everything the library would follow is followed here without recursion, and
//! a file that could overflow the stack is refused:
//!
//! - a page whose `/Parent` chain loops or is very long,
//! - `Do` operators nested too deeply (a form that draws itself), or so many of
//!   them that extraction would not end,
//! - font maps and font headers that open many brackets without closing them,
//!   which their parsers read recursively.
//!
//! This does not bound memory: a small compressed stream can expand until none
//! is left, and a font map can name billions of characters. Run untrusted files
//! in a worker that is stopped after a time limit.

use std::collections::HashSet;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};

use lopdf::content::Content;
use lopdf::{Dictionary, Document, Object, ObjectId, Stream};
use pdf_extract::{PlainTextOutput, output_doc};

/// The licence notice of `encoding_rs`, which this feature builds in. Whoever
/// ships a program or page with it has to include the notice.
pub const ENCODING_RS_NOTICE: &str = include_str!("../third-party/encoding_rs-WHATWG.txt");

/// Largest file accepted, in bytes.
pub const MAX_PDF_BYTES: usize = 64 * 1024 * 1024;

/// Longest chain of page tree nodes above a page.
const MAX_PARENTS: usize = 64;
/// Most `Do` operators inside one another.
const MAX_FORM_DEPTH: usize = 16;
/// Most `Do` operators carried out in one file.
const MAX_INVOCATIONS: usize = 10_000;
/// Most bytes of page and form content read in one file.
const MAX_CONTENT_BYTES: usize = 256 * 1024 * 1024;
/// Most brackets left open in one font map or font header; see [`openers`].
/// On a 1 MiB stack an unoptimised build overflows at about 200.
const MAX_OPENERS: usize = 128;

/// Why a PDF gave no text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PdfError {
    /// More than [`MAX_PDF_BYTES`].
    TooLarge,
    /// It needs a password.
    Encrypted,
    /// It could not be read.
    Malformed,
    /// Nested or repeated beyond the limits.
    TooComplex,
    /// It has no text, as a scanned page has none.
    NoText,
}

impl fmt::Display for PdfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::TooLarge => "the PDF is too large",
            Self::Encrypted => "the PDF needs a password",
            Self::Malformed => "the PDF could not be read",
            Self::TooComplex => "the PDF is nested or repeated beyond the limits",
            Self::NoText => "no text found (a scanned PDF has none to extract)",
        })
    }
}

impl std::error::Error for PdfError {}

/// The text of a PDF file, line by line, with blank lines between blocks.
///
/// # Errors
///
/// See [`PdfError`].
pub fn pdf_text(bytes: &[u8]) -> Result<String, PdfError> {
    if bytes.len() > MAX_PDF_BYTES {
        return Err(PdfError::TooLarge);
    }
    let text = catch_unwind(AssertUnwindSafe(|| {
        let mut document = Document::load_mem(bytes).map_err(|_| PdfError::Malformed)?;
        if document.is_encrypted() && document.decrypt("").is_err() {
            return Err(PdfError::Encrypted);
        }
        check_fonts(&mut document)?;
        check_pages(&document)?;
        let mut text = String::new();
        output_doc(&document, &mut PlainTextOutput::new(&mut text))
            .map_err(|_| PdfError::Malformed)?;
        Ok(text)
    }))
    .map_err(|_| PdfError::Malformed)??;
    if text.trim().is_empty() {
        return Err(PdfError::NoText);
    }
    Ok(text)
}

/// A stream's content as the extraction library reads it.
fn contents(stream: &Stream) -> Vec<u8> {
    if stream.filters().is_ok() {
        stream
            .decompressed_content()
            .unwrap_or_else(|_| stream.content.clone())
    } else {
        stream.content.clone()
    }
}

/// How deeply `data` could nest at most: its opening brackets, leaving out
/// arrays and strings that are closed again before anything could open inside.
/// Closing brackets are not subtracted, as one in a comment or string closes
/// nothing.
fn openers(data: &[u8]) -> usize {
    let flat = |i: usize| {
        let rest = &data[i + 1..];
        match data[i] {
            b'[' => {
                rest.iter().find(|b| {
                    !(b.is_ascii_hexdigit() || b.is_ascii_whitespace() || b"<>.-".contains(b))
                }) == Some(&b']')
            }
            b'(' => rest.iter().find(|b| b"()\\".contains(b)) == Some(&b')'),
            _ => false,
        }
    };
    let single = (0..data.len())
        .filter(|&i| matches!(data[i], b'(' | b'[' | b'{') && !flat(i))
        .count();
    single + data.windows(2).filter(|w| w == b"<<").count()
}

/// The streams that any dictionary names under `ToUnicode`, `Encoding` or
/// `FontFile`, the last marked. Does not recurse.
fn font_streams(document: &Document) -> Vec<(ObjectId, bool)> {
    let mut found = Vec::new();
    let mut pending: Vec<&Object> = document.objects.values().collect();
    while let Some(object) = pending.pop() {
        let dictionary = match object {
            Object::Dictionary(dictionary) => dictionary,
            Object::Stream(stream) => &stream.dict,
            Object::Array(items) => {
                pending.extend(items);
                continue;
            }
            _ => continue,
        };
        for (key, value) in dictionary {
            let program = key == b"FontFile";
            if (program || key == b"ToUnicode" || key == b"Encoding")
                && let Ok(id) = value.as_reference()
            {
                found.push((id, program));
            }
            pending.push(value);
        }
    }
    found
}

/// Refuse font maps and font headers their parsers could overflow on. What was
/// checked replaces the stream, so that it is also what is parsed.
fn check_fonts(document: &mut Document) -> Result<(), PdfError> {
    for (id, program) in font_streams(document) {
        let Ok(Object::Stream(stream)) = document.get_object_mut(id) else {
            continue;
        };
        let mut data = contents(stream);
        if program {
            // Only the plain header names the characters; the rest is binary.
            if let Some(end) = data.windows(5).position(|w| w == b"eexec") {
                data.truncate(end);
            }
        }
        if openers(&data) > MAX_OPENERS {
            return Err(PdfError::TooComplex);
        }
        stream.dict.remove(b"Filter");
        stream.dict.remove(b"DecodeParms");
        stream.set_content(data);
    }
    Ok(())
}

fn dereference<'a>(document: &'a Document, object: &'a Object) -> Result<&'a Object, PdfError> {
    match object {
        Object::Reference(id) => document.get_object(*id).map_err(|_| PdfError::Malformed),
        _ => Ok(object),
    }
}

/// The dictionary under `key`, if there is one.
fn dictionary<'a>(
    document: &'a Document,
    of: &'a Dictionary,
    key: &[u8],
) -> Option<&'a Dictionary> {
    let object = of.get(key).ok()?;
    dereference(document, object).ok()?.as_dict().ok()
}

/// The resources of a page: its own or the nearest above it.
fn resources<'a>(
    document: &'a Document,
    page: ObjectId,
    empty: &'a Dictionary,
) -> Result<&'a Dictionary, PdfError> {
    let mut node = document
        .get_dictionary(page)
        .map_err(|_| PdfError::Malformed)?;
    let mut found = None;
    let mut seen = HashSet::from([page]);
    // The whole chain is walked, as the library also looks up other values.
    loop {
        found = found.or_else(|| dictionary(document, node, b"Resources"));
        let Ok(parent) = node.get(b"Parent").and_then(Object::as_reference) else {
            return Ok(found.unwrap_or(empty));
        };
        if !seen.insert(parent) || seen.len() > MAX_PARENTS {
            return Err(PdfError::TooComplex);
        }
        let Ok(above) = document.get_dictionary(parent) else {
            return Ok(found.unwrap_or(empty));
        };
        node = above;
    }
}

/// Follow every `Do` of every page as the library will, within the limits.
fn check_pages(document: &Document) -> Result<(), PdfError> {
    let empty = Dictionary::new();
    let mut invocations = 0;
    let mut read = 0_usize;
    for page in document.get_pages().into_values() {
        let content = document
            .get_page_content(page)
            .map_err(|_| PdfError::Malformed)?;
        let mut pending = vec![(content, resources(document, page, &empty)?, 0)];
        while let Some((content, resources, depth)) = pending.pop() {
            read = read.saturating_add(content.len());
            if read > MAX_CONTENT_BYTES {
                return Err(PdfError::TooComplex);
            }
            let content = Content::decode(&content).map_err(|_| PdfError::Malformed)?;
            for operation in content.operations {
                if operation.operator != "Do" {
                    continue;
                }
                invocations += 1;
                if depth == MAX_FORM_DEPTH || invocations > MAX_INVOCATIONS {
                    return Err(PdfError::TooComplex);
                }
                let name = operation
                    .operands
                    .first()
                    .and_then(|o| o.as_name().ok())
                    .ok_or(PdfError::Malformed)?;
                let form = dictionary(document, resources, b"XObject")
                    .and_then(|x| x.get(name).ok())
                    .ok_or(PdfError::Malformed)?;
                let form = dereference(document, form)?
                    .as_stream()
                    .map_err(|_| PdfError::Malformed)?;
                let inner = dictionary(document, &form.dict, b"Resources").unwrap_or(resources);
                let content = contents(form);
                read = read.saturating_add(content.len());
                if read > MAX_CONTENT_BYTES {
                    return Err(PdfError::TooComplex);
                }
                pending.push((content, inner, depth + 1));
            }
        }
    }
    Ok(())
}
