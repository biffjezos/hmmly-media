//! A small, dependency-free HTML-to-text pass.

/// Elements whose whole body is dropped.
const RAW_ELEMENTS: [(&str, &str); 2] = [("<script", "</script>"), ("<style", "</style>")];

/// The named entities that are decoded.
const ENTITIES: [(&str, char); 7] = [
    ("&nbsp;", ' '),
    ("&amp;", '&'),
    ("&lt;", '<'),
    ("&gt;", '>'),
    ("&quot;", '"'),
    ("&#39;", '\''),
    ("&apos;", '\''),
];

/// Drop `<script>` and `<style>` bodies, strip all other tags and decode the
/// few named entities that show up in ordinary web pages, each once. It is
/// intentionally not a full HTML parser: good enough to keep markup out of a
/// text, not a sanitizer. Its output must not be treated as safe HTML.
///
/// Runs in time linear in the input.
#[must_use]
pub fn strip_html(input: &str) -> String {
    // ASCII lowercasing keeps every byte offset.
    let lower = input.to_ascii_lowercase();
    // Cleared once a closing tag is known not to occur in the rest.
    let mut may_close = [true; RAW_ELEMENTS.len()];
    let mut out = String::with_capacity(input.len());
    let mut rest = 0usize;
    while let Some(found) = input[rest..].find('<') {
        let open = rest + found;
        out.push_str(&input[rest..open]);
        if let Some(end) = skip_raw_element(&lower[open..], &mut may_close) {
            rest = open + end;
        } else if let Some(close) = input[open..].find('>') {
            rest = open + close + 1;
        } else {
            // Unterminated '<': the rest is text.
            rest = open;
            break;
        }
    }
    out.push_str(&input[rest..]);
    decode_entities(&out)
}

/// The length of the raw element at the start of `tail`, if a closed one starts
/// there.
fn skip_raw_element(tail: &str, may_close: &mut [bool; RAW_ELEMENTS.len()]) -> Option<usize> {
    for ((open, close), possible) in RAW_ELEMENTS.iter().zip(may_close) {
        if *possible && tail.starts_with(open) {
            let end = tail.find(close).map(|at| at + close.len());
            *possible = end.is_some();
            return end;
        }
    }
    None
}

/// Decode entities in one left-to-right pass, so `&amp;lt;` stays `&lt;`.
fn decode_entities(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let (decoded, used) = ENTITIES
            .iter()
            .find(|(name, _)| rest.starts_with(name))
            .map_or(('&', 1), |&(name, c)| (c, name.len()));
        out.push(decoded);
        rest = &rest[used..];
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_basic_tags() {
        let html = "<html><body><h1>Title</h1><p>Hello <b>world</b>!</p></body></html>";
        assert_eq!(strip_html(html), "TitleHello world!");
    }

    #[test]
    fn drops_script_and_style_bodies() {
        let html =
            "<p>keep</p><SCRIPT>var x = 1 < 2;</Script><style>.a{color:red}</style><p>me</p>";
        assert_eq!(strip_html(html), "keepme");
    }

    #[test]
    fn decodes_each_entity_once() {
        assert_eq!(
            strip_html("Fish &amp; Chips &mdash;? &lt;tag&gt;"),
            "Fish & Chips &mdash;? <tag>"
        );
        assert_eq!(strip_html("&amp;lt; &amp;amp; & &"), "&lt; &amp; & &");
    }

    #[test]
    fn unterminated_markup_and_non_ascii_text() {
        assert_eq!(strip_html("a < b"), "a < b");
        assert_eq!(
            strip_html("<p>caf\u{e9} \u{1f980}</p>"),
            "caf\u{e9} \u{1f980}"
        );
        assert_eq!(strip_html("<script>x"), "x");
    }

    #[test]
    fn many_unclosed_raw_elements_stay_fast() {
        let count = if cfg!(miri) { 100 } else { 300_000 };
        assert_eq!(strip_html(&"<script>".repeat(count)), "");
        assert_eq!(strip_html(&"<style>a".repeat(count)), "a".repeat(count));
    }
}
