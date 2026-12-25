//! Text files with a `---` frontmatter block: the URL list that names what to
//! download, and the saved document, one or several to a file.
//!
//! The frontmatter is the small part of YAML these files use: maps, lists,
//! quoted and plain scalars, inline lists and `|` or `>` blocks. Input is
//! untrusted and bounded. Text that is not such a file is `None`; a file that
//! is one and breaks a limit is an error.

use std::collections::HashSet;
use std::fmt;

use serde::{Deserialize, Serialize};

mod yaml;

use yaml::Value;

/// Largest file read, in bytes.
pub const MAX_FILE_BYTES: usize = 64 * 1024 * 1024;
/// Largest frontmatter block, in bytes.
pub const MAX_HEADER_BYTES: usize = 4 * 1024 * 1024;
/// Most maps and lists nested inside one another in a frontmatter block.
pub const MAX_DEPTH: usize = 16;

/// Why a file was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocfileError {
    /// More than [`MAX_FILE_BYTES`] or [`MAX_HEADER_BYTES`].
    TooLarge,
    /// Nested deeper than [`MAX_DEPTH`].
    TooDeep,
}

impl fmt::Display for DocfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::TooLarge => "the file is too large",
            Self::TooDeep => "the file header is nested too deeply",
        })
    }
}

impl std::error::Error for DocfileError {}

/// What a list or a saved document says about a source.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Meta {
    /// Title given by a list.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Description.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Author.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
    /// Date, as written.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub date: Option<String>,
    /// Language.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Tags, from `tags` or `category`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    /// Training weight, not negative.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
}

/// One download of a URL list.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UrlEntry {
    /// The address; empty when the entry has none.
    pub url: String,
    /// What the list says about it.
    pub meta: Meta,
}

/// One saved document.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Document {
    /// Its name.
    pub title: String,
    /// What kind of text it is.
    pub kind: String,
    /// Where it came from; empty if not downloaded.
    pub url: String,
    /// Further values.
    pub meta: Meta,
    /// The text.
    pub text: String,
}

/// The frontmatter block `text` starts with, and the bytes it takes: a `---`
/// line, at least one line, and a closing `---` line.
fn frontmatter(text: &str) -> Result<Option<(&str, usize)>, DocfileError> {
    let bom = if text.starts_with('\u{feff}') { 3 } else { 0 };
    let mut lines = text[bom..].split_inclusive('\n');
    let is_rule = |line: &str| {
        let line = line
            .strip_suffix('\n')
            .map_or(line, |l| l.strip_suffix('\r').unwrap_or(l));
        line.trim_end_matches([' ', '\t']) == "---"
    };
    let Some(first) = lines.next().filter(|l| l.ends_with('\n') && is_rule(l)) else {
        return Ok(None);
    };
    let start = bom + first.len();
    let mut at = start;
    for (number, line) in lines.enumerate() {
        if number > 0 && is_rule(line) {
            let header = &text[start..at];
            let header = header.strip_suffix('\n').unwrap_or(header);
            let header = header.strip_suffix('\r').unwrap_or(header);
            return Ok(Some((header, at + line.len())));
        }
        at += line.len();
        if at - start > MAX_HEADER_BYTES {
            return Err(DocfileError::TooLarge);
        }
    }
    Ok(None)
}

/// The frontmatter of the wanted `type` and the bytes it takes.
fn typed(text: &str, kind: &str) -> Result<Option<(Value, usize)>, DocfileError> {
    let Some((header, length)) = frontmatter(text)? else {
        return Ok(None);
    };
    let header = yaml::parse(header)?;
    let matches = header
        .text("type")
        .is_some_and(|t| t.to_lowercase() == kind);
    Ok(matches.then_some((header, length)))
}

fn meta(header: &Value) -> Meta {
    let field = |key| {
        header
            .text(key)
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(str::to_owned)
    };
    let tags = match header.get("tags").or_else(|| header.get("category")) {
        Some(Value::List(list)) => list.iter().filter_map(Value::as_text).collect(),
        Some(Value::Text(text)) => text.split(',').collect(),
        _ => Vec::new(),
    };
    Meta {
        title: field("title"),
        description: field("description"),
        author: field("author"),
        date: field("date"),
        language: field("language"),
        tags: tags
            .into_iter()
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_owned)
            .collect(),
        weight: header
            .text("weight")
            .and_then(|w| w.trim().parse::<f64>().ok())
            .filter(|w| w.is_finite() && *w >= 0.0),
    }
}

/// The downloads a URL-list document asks for: the `sources` of its header,
/// then each further line of its body that is not blank or a `#` comment. An
/// address listed twice is taken once. `None` if the text is not a document of
/// `type: url-list`.
///
/// # Errors
///
/// See [`DocfileError`].
pub fn parse_url_list(text: &str) -> Result<Option<Vec<UrlEntry>>, DocfileError> {
    if text.len() > MAX_FILE_BYTES {
        return Err(DocfileError::TooLarge);
    }
    let Some((header, length)) = typed(text, "url-list")? else {
        return Ok(None);
    };
    let mut entries = Vec::new();
    let mut seen = HashSet::new();
    let mut add = |url: &str, meta: Meta| {
        if url.is_empty() || seen.insert(url.to_owned()) {
            entries.push(UrlEntry {
                url: url.to_owned(),
                meta,
            });
        }
    };
    if let Some(Value::List(sources)) = header.get("sources") {
        for source in sources {
            match source {
                Value::Text(url) => add(url, Meta::default()),
                Value::Map(_) => add(source.text("url").unwrap_or_default(), meta(source)),
                Value::List(_) => add("", meta(source)),
            }
        }
    }
    for line in text[length..].split('\n') {
        let line = line.trim();
        if !line.is_empty() && !line.starts_with('#') {
            add(line, Meta::default());
        }
    }
    Ok(Some(entries))
}

fn quote(value: &str) -> String {
    serde_json::Value::from(value).to_string()
}

/// `document` as saved: a header and the text. The header gives the text's
/// length in UTF-16 units, so that several documents can share a file without
/// a text ever being mistaken for a header. `meta.title` is not written: the
/// document's title is.
#[must_use]
pub fn format_document(document: &Document) -> String {
    let meta = &document.meta;
    let mut lines = vec!["---".to_owned(), "type: document".to_owned()];
    if !document.url.is_empty() {
        lines.push(format!("url: {}", quote(&document.url)));
    }
    lines.push(format!("title: {}", quote(&document.title)));
    lines.push(format!("kind: {}", quote(&document.kind)));
    for (key, value) in [
        ("description", &meta.description),
        ("author", &meta.author),
        ("date", &meta.date),
        ("language", &meta.language),
    ] {
        if let Some(value) = value.as_deref().filter(|v| !v.is_empty()) {
            lines.push(format!("{key}: {}", quote(value)));
        }
    }
    if let Some(weight) = meta.weight.filter(|w| w.is_finite()) {
        lines.push(format!("weight: {weight}"));
    }
    if !meta.tags.is_empty() {
        lines.push("tags:".to_owned());
        lines.extend(meta.tags.iter().map(|t| format!("  - {}", quote(t))));
    }
    lines.push(format!("length: {}", document.text.encode_utf16().count()));
    lines.push("---".to_owned());
    format!("{}\n{}\n", lines.join("\n"), document.text)
}

/// The first bytes of `text` that make up `units` UTF-16 units.
fn utf16_prefix(text: &str, units: usize) -> usize {
    let mut left = units;
    for (at, c) in text.char_indices() {
        if left == 0 {
            return at;
        }
        left = left.saturating_sub(c.len_utf16());
    }
    text.len()
}

/// Every saved document in a file, up to the first thing that is not one.
/// `None` if the text does not open with a `type: document` header.
///
/// # Errors
///
/// See [`DocfileError`].
pub fn parse_documents(text: &str) -> Result<Option<Vec<Document>>, DocfileError> {
    if text.len() > MAX_FILE_BYTES {
        return Err(DocfileError::TooLarge);
    }
    let mut documents = Vec::new();
    let mut rest = text;
    loop {
        rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == '\u{feff}');
        let Some((header, length)) = typed(rest, "document")? else {
            break;
        };
        rest = &rest[length..];
        let stated = header
            .text("length")
            .and_then(|l| l.trim().parse::<usize>().ok());
        let end = stated.map_or(rest.len(), |units| utf16_prefix(rest, units));
        let (mut body, tail) = rest.split_at(end);
        rest = tail;
        if stated.is_none() {
            body = body
                .strip_suffix('\n')
                .map_or(body, |b| b.strip_suffix('\r').unwrap_or(b));
        }
        let value = |key| header.text(key).unwrap_or_default().to_owned();
        let url = value("url");
        let mut meta = meta(&header);
        // The title is the document's own name; it is metadata only for a
        // download whose list gave it one, which differs from the address.
        if url.is_empty() || meta.title.as_deref() == Some(url.as_str()) {
            meta.title = None;
        }
        documents.push(Document {
            title: value("title"),
            kind: value("kind"),
            url,
            meta,
            text: body.to_owned(),
        });
    }
    Ok((!documents.is_empty()).then_some(documents))
}

#[cfg(test)]
mod tests;
