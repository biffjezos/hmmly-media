//! The part of YAML the frontmatter uses.

use std::collections::BTreeMap;

use crate::{DocfileError, MAX_DEPTH};

#[derive(Debug)]
pub(crate) enum Value {
    Text(String),
    List(Vec<Value>),
    Map(BTreeMap<String, Value>),
}

impl Value {
    pub(crate) fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Self::Map(map) => map.get(key),
            _ => None,
        }
    }

    pub(crate) fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(text) => Some(text),
            _ => None,
        }
    }

    pub(crate) fn text(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(Value::as_text)
    }
}

pub(crate) fn parse(text: &str) -> Result<Value, DocfileError> {
    let lines: Vec<&str> = text
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect();
    block(&lines, 0)
}

fn indent(line: &str) -> usize {
    line.chars().take_while(|c| c.is_whitespace()).count()
}

fn is_blank(line: &str) -> bool {
    let line = line.trim();
    line.is_empty() || line.starts_with('#')
}

/// `key: rest`, with a key of ASCII letters, digits, `_` and `-`.
fn key_line(line: &str) -> Option<(&str, &str)> {
    let (key, rest) = line.split_once(':')?;
    let word = !key.is_empty()
        && key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    let spaced = rest.is_empty() || rest.starts_with([' ', '\t']);
    (word && spaced).then(|| (key, rest.trim()))
}

/// Whether the text opens with `scheme://`.
fn is_url(text: &str) -> bool {
    text.split_once("://").is_some_and(|(scheme, _)| {
        scheme.starts_with(|c: char| c.is_ascii_alphabetic())
            && scheme
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'.' | b'-'))
    })
}

fn scalar(text: &str) -> String {
    let text = text.trim();
    for quote in ['"', '\''] {
        if let Some(inner) = text.strip_prefix(quote).and_then(|t| t.strip_suffix(quote)) {
            return if quote == '"' {
                serde_json::from_str(text).unwrap_or_else(|_| inner.to_owned())
            } else {
                inner.replace("''", "'")
            };
        }
    }
    // A comment starts at a `#` after white space.
    let comment = text
        .match_indices('#')
        .find(|&(at, _)| text[..at].ends_with(char::is_whitespace));
    comment
        .map_or(text, |(at, _)| text[..at].trim_end())
        .to_owned()
}

fn inline_list(text: &str) -> Value {
    let inner = text.strip_prefix('[').unwrap_or(text);
    let mut chars = inner.chars();
    chars.next_back();
    let items = chars.as_str().split(',').map(scalar);
    Value::List(items.filter(|i| !i.is_empty()).map(Value::Text).collect())
}

/// A `|` or `>` block from `start`, and the line after it.
fn block_scalar(folded: bool, lines: &[&str], start: usize, key_indent: usize) -> (Value, usize) {
    let mut end = start;
    while lines
        .get(end)
        .is_some_and(|l| l.trim().is_empty() || indent(l) > key_indent)
    {
        end += 1;
    }
    let mut body = &lines[start..end];
    while let Some((_, head)) = body.split_last().filter(|(l, _)| l.trim().is_empty()) {
        body = head;
    }
    let filled = body.iter().filter(|l| !l.trim().is_empty());
    let base = filled.map(|l| indent(l)).min().unwrap_or(0);
    let text: Vec<String> = body
        .iter()
        .map(|l| {
            if l.trim().is_empty() {
                String::new()
            } else {
                l.chars().skip(base).collect()
            }
        })
        .collect();
    let text = if folded {
        // Blank lines separate paragraphs; the lines of one are joined.
        text.split(|l| l.trim_matches(' ').is_empty())
            .map(|lines| {
                let words: Vec<&str> = lines.iter().map(|l| l.trim()).collect();
                words.join(" ")
            })
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        text.join("\n")
    };
    (Value::Text(text), end)
}

/// The value of a key whose line, `lines[at]`, ends in `rest`, and the line
/// after it.
fn value(
    rest: &str,
    lines: &[&str],
    at: usize,
    key_indent: usize,
    depth: usize,
) -> Result<(Value, usize), DocfileError> {
    if rest.starts_with(['|', '>']) {
        let folded = rest.starts_with('>');
        return Ok(block_scalar(folded, lines, at + 1, key_indent));
    }
    if !rest.is_empty() {
        let value = if rest.starts_with('[') {
            inline_list(rest)
        } else {
            Value::Text(scalar(rest))
        };
        return Ok((value, at + 1));
    }
    let mut end = at + 1;
    while lines.get(end).is_some_and(|l| {
        is_blank(l)
            || indent(l) > key_indent
            || (indent(l) == key_indent && l.trim().starts_with('-'))
    }) {
        end += 1;
    }
    let inner = &lines[at + 1..end];
    if inner.iter().all(|l| is_blank(l)) {
        return Ok((Value::Text(String::new()), end));
    }
    Ok((block(inner, depth + 1)?, end))
}

/// A map or a list.
fn block(lines: &[&str], depth: usize) -> Result<Value, DocfileError> {
    if depth > MAX_DEPTH {
        return Err(DocfileError::TooDeep);
    }
    let Some(first) = lines.iter().find(|l| !is_blank(l)) else {
        return Ok(Value::Map(BTreeMap::new()));
    };
    let base = indent(first);
    if first.trim().starts_with('-') {
        return list(lines, base, depth);
    }
    let mut map = BTreeMap::new();
    let mut at = 0;
    while let Some(line) = lines.get(at) {
        match key_line(line.trim()) {
            Some((key, rest)) if !is_blank(line) && indent(line) == base => {
                let (found, next) = value(rest, lines, at, base, depth)?;
                map.insert(key.to_ascii_lowercase(), found);
                at = next;
            }
            _ => at += 1,
        }
    }
    Ok(Value::Map(map))
}

fn list(lines: &[&str], base: usize, depth: usize) -> Result<Value, DocfileError> {
    let mut items = Vec::new();
    let mut at = 0;
    while let Some(line) = lines.get(at) {
        if is_blank(line) {
            at += 1;
            continue;
        }
        let line = line.trim();
        let content = line.strip_prefix('-').unwrap_or(line);
        let content = content.trim_start_matches([' ', '\t']);
        let mut end = at + 1;
        while lines
            .get(end)
            .is_some_and(|l| is_blank(l) || indent(l) > base)
        {
            end += 1;
        }
        if key_line(content).is_some() && !is_url(content) {
            let head = format!("{}{content}", " ".repeat(base + 2));
            let mut inner = vec![head.as_str()];
            inner.extend_from_slice(&lines[at + 1..end]);
            items.push(block(&inner, depth + 1)?);
        } else {
            items.push(Value::Text(scalar(content)));
        }
        at = end;
    }
    Ok(Value::List(items))
}
