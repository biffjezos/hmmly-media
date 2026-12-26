# dom_smoothie, vendored

[dom_smoothie](https://github.com/niklak/dom_smoothie) 0.20.0 from crates.io,
MIT licensed (see `LICENSE`). It is kept here because three of its walks recurse
once per level of the page's tree, and a stack overflow aborts the process.

Changes against the published crate, and nothing else:

| File | Change |
|---|---|
| `src/prep_article.rs` `clean_styles` | explicit stack instead of recursion |
| `src/helpers.rs` `is_phrasing_content` | explicit stack instead of recursion |
| `src/readability.rs` `unwrap_noscript_images` | `noscript:has(img:only-child)` replaced, as `:has` recurses over the subtree |
| `rustfmt.toml` | added, so that the copy stays as published |
| `Cargo.toml` | tests, development dependencies and build profiles removed; its tests are not copied |

Drop this copy when a published version has no recursion.
