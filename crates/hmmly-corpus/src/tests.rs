use hmmly_pseudorandom::{PseudoRandom, RandomSource, SeededPseudoRandom};
use hmmly_tokenizer::{BASE_VOCAB_SIZE, BOS, STORY, TASK, TokenizerKind, TrainOptions};

use super::*;

#[test]
fn instruction_share_frames_windows_and_off_changes_nothing() {
    let text = "The captain watched the storm gather over the harbour. ".repeat(60);
    let mut plain = Corpus::new();
    plain.upsert("a", &text, false).unwrap();
    let mut framed = Corpus::new();
    framed.upsert("a", &text, false).unwrap();
    framed.set_subject("a", "A storm story");
    framed.set_instruction_share(1.0);
    let ctx = 64;
    let a = plain
        .sample_batch(1, ctx, &mut PseudoRandom::seed_from_u64(7))
        .unwrap();
    let b = framed
        .sample_batch(1, ctx, &mut PseudoRandom::seed_from_u64(7))
        .unwrap();
    assert!(!a.inputs.contains(&TASK));
    assert!(b.inputs.contains(&TASK));
    assert!(b.inputs.contains(&STORY));
    assert_eq!(b.inputs.len(), ctx);
    assert_eq!(&b.inputs[1..], &b.targets[..ctx - 1]);
    let mut off = Corpus::new();
    off.upsert("a", &text, false).unwrap();
    off.set_instruction_share(0.0);
    let c = off
        .sample_batch(1, ctx, &mut PseudoRandom::seed_from_u64(7))
        .unwrap();
    assert_eq!(a.inputs, c.inputs);
}

#[test]
fn weights_and_size_balance_shift_who_is_drawn() {
    let short = "the quick brown fox jumps over the lazy dog ".repeat(8);
    let long = "a wizard's job is to vex chumps quickly in fog ".repeat(80);
    let drawn = |balance: SourceBalance, w_short: f32| {
        let mut c = Corpus::new();
        c.upsert("short", &short, false).unwrap();
        c.upsert("long", &long, false).unwrap();
        c.set_balance(balance);
        c.set_weight("short", w_short);
        let mut rng = PseudoRandom::seed_from_u64(3);
        for _ in 0..200 {
            c.sample_batch(4, 16, &mut rng).unwrap();
        }
        let stats = c.per_source_stats();
        let count = |id: &str| stats.iter().find(|s| s.id == id).unwrap().sampled;
        f64::from(u32::try_from(count("short")).unwrap())
            / f64::from(u32::try_from(count("short") + count("long")).unwrap())
    };
    let even = drawn(SourceBalance::Even, 1.0);
    let by_size = drawn(SourceBalance::Size, 1.0);
    let boosted = drawn(SourceBalance::Even, 3.0);
    let silenced = drawn(SourceBalance::Even, 0.0);
    assert!((even - 0.5).abs() < 0.05, "{even}");
    assert!(by_size < 0.2, "{by_size}");
    assert!(boosted > 0.7, "{boosted}");
    assert!(silenced < f64::EPSILON);
}

#[test]
fn empty_corpus_cannot_sample() {
    let mut c = Corpus::new();
    assert!(!c.can_sample(8));
    let mut rng = PseudoRandom::seed_from_u64(0);
    assert!(c.sample_batch(2, 8, &mut rng).is_none());
}

#[test]
fn sample_batch_has_expected_shape_and_shift() {
    let mut c = Corpus::new();
    let text = "the quick brown fox jumps over the lazy dog ".repeat(20);
    c.upsert("a", &text, false).unwrap();
    let mut rng = PseudoRandom::seed_from_u64(42);
    let batch = c.sample_batch(3, 16, &mut rng).expect("should sample");
    assert_eq!(batch.inputs.len(), 3 * 16);
    assert_eq!(batch.targets.len(), 3 * 16);
    // target[i] for a window is input shifted by one token: check the
    // first row's overlap explicitly.
    for t in 0..15 {
        assert_eq!(batch.targets[t], batch.inputs[t + 1]);
    }
}

#[test]
fn removing_all_sources_makes_it_unsampleable_again() {
    let mut c = Corpus::new();
    c.upsert("a", "the quick brown fox jumps over the lazy dog", false)
        .unwrap();
    c.remove("a");
    assert!(!c.can_sample(4));
}

#[test]
fn sample_counts_credit_the_right_source_and_sum_to_windows_drawn() {
    let mut c = Corpus::new();
    c.upsert(
        "a",
        &"the quick brown fox jumps over the lazy dog ".repeat(20),
        false,
    )
    .unwrap();
    c.upsert(
        "b",
        &"a wizard's job is to vex chumps quickly in fog ".repeat(20),
        false,
    )
    .unwrap();
    let mut rng = PseudoRandom::seed_from_u64(7);
    let mut drawn = 0;
    for _ in 0..25 {
        drawn += c
            .sample_batch(4, 16, &mut rng)
            .expect("should sample")
            .batch_size;
    }
    let stats = c.per_source_stats();
    assert_eq!(stats.len(), 2);
    let total_sampled: u64 = stats.iter().map(|s| s.sampled).sum();
    assert_eq!(total_sampled, drawn as u64);
    // With 100 windows drawn from two comparably-sized sources, both
    // should have been sampled at least once — a bug that always
    // credited the first source (e.g. an off-by-one in the order
    // index) would leave the other at zero.
    assert!(stats.iter().all(|s| s.sampled > 0), "{stats:?}");
}

#[test]
fn every_source_contributes_to_the_held_out_stream() {
    // Two sources with disjoint vocabularies: if the held-out stream
    // came from the tail of the corpus it would contain only the
    // second one's tokens, and validation loss would be measuring a
    // different distribution rather than unseen text from the same
    // one.
    let mut c = Corpus::new();
    c.upsert("a", &"aaaa bbbb cccc dddd ".repeat(200), false)
        .unwrap();
    c.upsert("b", &"wwww xxxx yyyy zzzz ".repeat(200), false)
        .unwrap();
    assert!(c.can_validate(32));

    c.rebuild_flat_if_needed();
    let held: std::collections::HashSet<u32> = c.val_cache.iter().copied().collect();
    let from_a = held.contains(&(u32::from(b'a')));
    let from_b = held.contains(&(u32::from(b'z')));
    assert!(
        from_a && from_b,
        "both sources must appear in the held-out stream"
    );

    // And no training window can reach the held-out tokens: the two
    // streams are separate buffers.
    let mut rng = PseudoRandom::seed_from_u64(4);
    for _ in 0..20 {
        assert!(c.sample_batch(2, 32, &mut rng).is_some());
    }
}

#[test]
fn the_validation_set_is_the_same_every_time() {
    let mut c = Corpus::new();
    c.upsert(
        "a",
        &"the cave and the fire and the shadows on the wall. ".repeat(400),
        false,
    )
    .unwrap();
    let first = c.validation_batch(4, 32).expect("enough held-out text");
    for _ in 0..5 {
        let again = c.validation_batch(4, 32).expect("enough held-out text");
        assert_eq!(
            again.inputs, first.inputs,
            "the validation set must not move"
        );
        assert_eq!(again.targets, first.targets);
    }
}

#[test]
fn the_validation_set_spreads_across_the_held_out_stream() {
    let mut c = Corpus::new();
    for i in 0..6 {
        c.upsert(
            &format!("s{i}"),
            &format!("source {i} text. ").repeat(500),
            false,
        )
        .unwrap();
    }
    let batch = c.validation_batch(4, 32).expect("enough held-out text");
    // Four windows drawn from four different places: if they were
    // the first four in a row they would share most of their tokens.
    let windows: Vec<&[u32]> = batch.inputs.chunks(32).collect();
    assert_eq!(windows.len(), 4);
    assert!(
        windows[0] != windows[3],
        "windows from opposite ends of the stream should differ"
    );
}

#[test]
fn no_validation_set_without_enough_held_out_text() {
    let mut c = Corpus::new();
    c.upsert("a", "too short", false).unwrap();
    assert!(c.validation_batch(4, 32).is_none());
}

#[test]
fn a_held_out_window_never_spans_two_sources_either() {
    let mut c = Corpus::new();
    // Six sources with disjoint vocabularies, so a window that
    // crossed a seam would hold tokens from two of them.
    for letter in ["a", "b", "c", "d", "e", "f"] {
        c.upsert(letter, &format!("{letter} ").repeat(4000), false)
            .unwrap();
    }
    let batch = c.validation_batch(6, 16).expect("enough held-out text");
    for window in batch.inputs.chunks(16) {
        // Each source is one letter and a space, so a window inside
        // one has at most three distinct ids counting the boundary
        // tokens. One that crossed a seam would carry two letters.
        let mut letters: Vec<u32> = window
            .iter()
            .copied()
            .filter(|&id| (u32::from(b'a')..=u32::from(b'f')).contains(&id))
            .collect();
        letters.sort_unstable();
        letters.dedup();
        assert!(
            letters.len() <= 1,
            "a held-out window crossed a source seam: {letters:?}"
        );
    }
}

/// The probe and the held-out set are drawn the same way, from the
/// two halves of the same split. That is what makes their difference
/// mean something.
#[test]
fn the_training_probe_matches_the_held_out_set_in_shape() {
    let mut c = Corpus::new();
    for i in 0..4 {
        c.upsert(
            &format!("s{i}"),
            &format!("source {i} text here. ").repeat(600),
            false,
        )
        .unwrap();
    }
    let probe = c.training_probe_batch(8, 32).expect("training text");
    let held = c.validation_batch(8, 32).expect("held-out text");
    assert_eq!(probe.batch_size, held.batch_size);
    assert_eq!(probe.context_len, held.context_len);
    // And both are fixed.
    assert_eq!(c.training_probe_batch(8, 32).unwrap().inputs, probe.inputs);
    assert_eq!(c.validation_batch(8, 32).unwrap().inputs, held.inputs);
    // Drawn from different halves, so they are not the same text.
    assert_ne!(probe.inputs, held.inputs);
}

#[test]
fn a_training_window_never_spans_two_sources() {
    // Two sources with disjoint alphabets: a window containing both
    // would be a window that crossed the seam between scripts.
    let mut c = Corpus::new();
    c.upsert("a", &"aaaa ".repeat(500), false).unwrap();
    c.upsert("b", &"zzzz ".repeat(500), false).unwrap();
    let mut rng = PseudoRandom::seed_from_u64(9);
    for _ in 0..100 {
        let batch = c.sample_batch(4, 32, &mut rng).expect("batch");
        for window in batch.inputs.chunks(32) {
            let has_a = window.contains(&(u32::from(b'a')));
            let has_z = window.contains(&(u32::from(b'z')));
            assert!(!(has_a && has_z), "window spans two sources: {window:?}");
        }
    }
}

#[test]
fn a_tiny_corpus_has_no_validation_split() {
    let mut c = Corpus::new();
    c.upsert("a", "the quick brown fox jumps over the lazy dog", false)
        .unwrap();
    assert!(!c.can_validate(32), "too little text to hold any out");
    // ...and training still works.
    let mut rng = PseudoRandom::seed_from_u64(1);
    assert!(c.sample_batch(1, 4, &mut rng).is_some());
}

#[test]
fn sampling_sometimes_lands_exactly_on_a_source_boundary() {
    let mut c = Corpus::new();
    let text = "the quick brown fox jumps over the lazy dog ".repeat(20);
    c.upsert("a", &text, false).unwrap();
    c.upsert("b", &text, false).unwrap();
    let mut rng = PseudoRandom::seed_from_u64(7);
    let mut boundary_hits = 0;
    let trials = 500;
    for _ in 0..trials {
        let batch = c.sample_batch(1, 16, &mut rng).unwrap();
        if batch.inputs[0] == BOS {
            boundary_hits += 1;
        }
    }
    // Should land on a boundary roughly DEFAULT_BOUNDARY_SAMPLE_RATE of
    // the time (40%) - well above what a uniformly random start over a
    // corpus this size would produce by chance (a fraction of a
    // percent), and comfortably below 100%.
    let rate = f64::from(boundary_hits) / f64::from(trials);
    assert!(rate > 0.2 && rate < 0.6, "boundary-aligned rate was {rate}");
}

#[test]
fn boundary_sample_rate_is_a_training_setting() {
    let mut c = Corpus::new();
    let text = "the quick brown fox jumps over the lazy dog ".repeat(20);
    c.upsert("a", &text, false).unwrap();
    c.set_boundary_sample_rate(1.0);
    let mut rng = PseudoRandom::seed_from_u64(3);
    for _ in 0..10 {
        let batch = c.sample_batch(1, 16, &mut rng).unwrap();
        assert_eq!(
            batch.inputs[0], BOS,
            "rate of 1.0 should always land on a boundary"
        );
    }
    c.set_boundary_sample_rate(0.0);
    let mut boundary_hits = 0;
    for _ in 0..200 {
        let batch = c.sample_batch(1, 16, &mut rng).unwrap();
        if batch.inputs[0] == BOS {
            boundary_hits += 1;
        }
    }
    assert!(
        boundary_hits < 20,
        "rate of 0.0 should almost never land on a boundary, got {boundary_hits}/200"
    );
    // Out-of-range values are clamped, not rejected.
    c.set_boundary_sample_rate(5.0);
    assert!((c.boundary_sample_rate() - 1.0).abs() < f32::EPSILON);
    c.set_boundary_sample_rate(-1.0);
    assert!(c.boundary_sample_rate().abs() < f32::EPSILON);
}

#[test]
fn sample_batch_covers_every_window_once_before_repeating_any() {
    // 94 distinct printable characters, none repeated anywhere in the
    // source - so any two windows starting at different offsets are
    // guaranteed to differ, and a duplicate in `starts` below can only
    // mean the same window was drawn twice.
    let text: String = (0x21u8..=0x7E_u8).map(|b| b as char).collect();
    let mut c = Corpus::new();
    c.upsert("a", &text, false).unwrap();
    c.set_boundary_sample_rate(0.0);
    let mut rng = PseudoRandom::seed_from_u64(11);
    let mut starts = std::collections::HashSet::new();
    // context_len 8 over this source holds 11 non-overlapping
    // windows; drawing 10 stays inside that one pass; a repeat among
    // them means a window was drawn twice before all 11 were seen.
    for _ in 0..10 {
        let batch = c.sample_batch(1, 8, &mut rng).unwrap();
        starts.insert(batch.inputs.clone());
    }
    assert_eq!(
        starts.len(),
        10,
        "one pass should not repeat a window before covering the others"
    );
}

#[test]
fn consecutive_draws_favor_different_sources() {
    let mut c = Corpus::new();
    for letter in ["a", "b", "c", "d"] {
        c.upsert(letter, &format!("{letter} ").repeat(4000), false)
            .unwrap();
    }
    c.set_boundary_sample_rate(0.0);
    let mut rng = PseudoRandom::seed_from_u64(13);
    let mut last: Option<String> = None;
    let mut adjacent_repeats = 0;
    for _ in 0..200 {
        let before = c.per_source_stats();
        c.sample_batch(1, 16, &mut rng).unwrap();
        let after = c.per_source_stats();
        // The one source whose sample count just went up is the one
        // this draw came from — unambiguous, unlike inspecting the
        // window's own bytes (two different sources can share a byte
        // value at the offset a window happens to start on).
        let drawn = after
            .iter()
            .find(|a| {
                let prior = before
                    .iter()
                    .find(|b| b.id == a.id)
                    .map_or(0, |b| b.sampled);
                a.sampled > prior
            })
            .map(|s| s.id.clone())
            .expect("exactly one source's count should have moved");
        if last.as_deref() == Some(drawn.as_str()) {
            adjacent_repeats += 1;
        }
        last = Some(drawn);
    }
    assert_eq!(
        adjacent_repeats, 0,
        "the same source was drawn twice in a row"
    );
}

#[test]
fn last_batch_draws_names_where_each_window_of_the_latest_batch_came_from() {
    let mut c = Corpus::new();
    for letter in ["a", "b", "c"] {
        c.upsert(letter, &format!("{letter} ").repeat(4000), false)
            .unwrap();
    }
    let mut rng = PseudoRandom::seed_from_u64(3);
    let batch = c.sample_batch(3, 16, &mut rng).expect("should sample");
    assert_eq!(c.last_batch_draws().len(), batch.batch_size);
    assert!(c.last_batch_draws().iter().all(|d| !d.excerpt.is_empty()));
    // Replaced wholesale, not accumulated across calls.
    let second = c.sample_batch(2, 16, &mut rng).expect("should sample");
    assert_eq!(c.last_batch_draws().len(), second.batch_size);
}

#[test]
fn upsert_and_remove_tracks_counts() {
    let mut c = Corpus::new();
    c.upsert("a", "hello world", false).unwrap();
    assert_eq!(c.num_sources(), 1);
    assert!(c.total_tokens() > 0);
    c.upsert("b", "goodbye world", false).unwrap();
    assert_eq!(c.num_sources(), 2);
    assert!(c.remove("a"));
    assert_eq!(c.num_sources(), 1);
    assert!(!c.remove("nonexistent"));
}

#[test]
fn edit_replaces_not_duplicates() {
    let mut c = Corpus::new();
    c.upsert("a", "short", false).unwrap();
    let first_len = c.total_tokens();
    c.upsert("a", "a much longer piece of text than before", false)
        .unwrap();
    assert_eq!(c.num_sources(), 1);
    assert!(c.total_tokens() > first_len);
}

fn bpe(vocab_size: usize) -> TrainOptions {
    TrainOptions {
        kind: TokenizerKind::Bpe,
        vocab_size,
    }
}

#[test]
fn learning_a_vocabulary_shortens_the_token_stream() {
    let mut c = Corpus::new();
    let text = "INT. KITCHEN - DAY\n\nJANE\nWhere were you?\n\nJOHN\nOut.\n".repeat(40);
    c.upsert("a", &text, false).unwrap();
    let before = c.total_tokens();
    let vocab = c
        .learn_vocabulary(bpe(600), &VocabularyCache::new(), &mut |_| {})
        .unwrap()
        .expect("there is text to learn from");
    assert!(vocab > BASE_VOCAB_SIZE, "no merges were learned");
    let after = c.total_tokens();
    assert!(
        after < before,
        "expected fewer tokens after BPE, {before} -> {after}"
    );
}

#[test]
fn vocabulary_size_scales_with_the_corpus() {
    // A scene: a small vocabulary. A shelf of scripts: the ceiling.
    assert_eq!(suggested_vocab_size(0), 512);
    assert_eq!(suggested_vocab_size(2_000), 512);
    assert!(suggested_vocab_size(200_000) > 1_000);
    assert!(suggested_vocab_size(5_000_000) > 4_096);
}

#[test]
fn seen_tokens_marks_only_what_the_corpus_contains() {
    let mut c = Corpus::new();
    c.upsert("a", "abc abc abc", false).unwrap();
    let seen = c.seen_tokens();
    assert!(seen[b'a' as usize], "'a' is in the text");
    assert!(!seen[b'Z' as usize], "'Z' is not");
    assert!(!seen[200], "no high byte is");
}

#[test]
fn a_unigram_vocabulary_is_learned_and_encodes_the_corpus() {
    let mut c = Corpus::new();
    let text = "INT. KITCHEN - DAY\n\nJANE\nWhere were you?\n\nJOHN\nOut.\n".repeat(40);
    c.upsert("a", &text, false).unwrap();
    let before = c.total_tokens();
    let options = TrainOptions {
        kind: TokenizerKind::Unigram,
        vocab_size: 600,
    };
    let vocab = c
        .learn_vocabulary(options, &VocabularyCache::new(), &mut |_| {})
        .unwrap()
        .unwrap();
    assert!(vocab > BASE_VOCAB_SIZE, "no pieces were learned");
    assert_eq!(c.tokenizer().kind(), TokenizerKind::Unigram);
    assert!(c.total_tokens() < before);
}

#[test]
fn learning_a_vocabulary_needs_text() {
    assert_eq!(
        Corpus::new().learn_vocabulary(bpe(600), &VocabularyCache::new(), &mut |_| {}),
        Ok(None)
    );
}

#[test]
fn cleaned_text_is_available_and_cleared_on_remove() {
    let mut c = Corpus::new();
    // Leading indentation is deliberately preserved (screenplay
    // formatting relies on it - see prep.rs); internal whitespace runs
    // and trailing whitespace still get cleaned up.
    c.upsert("a", "  Hello   world  ", false).unwrap();
    assert_eq!(c.cleaned_text("a"), Some("  Hello world"));
    c.remove("a");
    assert_eq!(c.cleaned_text("a"), None);
}
#[test]
fn duplicate_sources_are_reported_not_removed() {
    let mut c = Corpus::new();
    c.upsert("a", "INT. KITCHEN - DAY\n\nJANE\nHi.", false)
        .unwrap();
    c.upsert("copy", "INT. KITCHEN - DAY\n\nJANE\nHi.", false)
        .unwrap();
    c.upsert("other", "EXT. GARDEN - NIGHT\n\nJOHN\nBye.", false)
        .unwrap();
    assert_eq!(c.duplicate_sources(), vec!["copy".to_string()]);
    assert_eq!(
        c.num_sources(),
        3,
        "reporting a duplicate must not remove it"
    );
}
#[test]
fn set_sample_count_restores_a_persisted_value() {
    let mut c = Corpus::new();
    c.upsert("a", "hello world", false).unwrap();
    c.set_sample_count("a", 4_200);
    assert_eq!(c.per_source_stats()[0].sampled, 4_200);
    // A count for a source that no longer exists is dropped rather
    // than resurrecting a phantom entry.
    c.set_sample_count("nonexistent", 99);
    assert!(c.per_source_stats().iter().all(|s| s.id != "nonexistent"));
}

#[test]
fn per_source_stats_stay_aligned_when_a_source_is_too_small_to_hold_out() {
    // "a" is long enough to split into train/held-out; "b" is a few
    // words, well under the 32-token floor, so it stays entirely in
    // training. Before the val_spans fix this shifted every stat
    // after "b" onto the wrong source.
    let mut c = Corpus::new();
    c.upsert(
        "a",
        &"the cave and the fire and the shadows on the wall. ".repeat(200),
        false,
    )
    .unwrap();
    c.upsert("b", "too short to hold out", false).unwrap();
    c.upsert(
        "c",
        &"the cave and the fire and the shadows on the wall. ".repeat(200),
        false,
    )
    .unwrap();
    let stats = c.per_source_stats();
    let by_id = |id: &str| stats.iter().find(|s| s.id == id).unwrap();
    assert_eq!(by_id("b").held_out_tokens, 0);
    assert!(by_id("a").held_out_tokens > 0);
    assert!(by_id("c").held_out_tokens > 0);
}

/// One source of single bytes, so that a window names its own place.
fn printable() -> Corpus {
    let text: String = (0x21u8..=0x7E_u8).map(char::from).collect();
    let mut c = Corpus::new();
    c.upsert("a", &text, false).unwrap();
    c.set_boundary_sample_rate(0.0);
    c
}

/// The order scriptonait's `WindowCursor` draws a pass in: a shuffle seeded
/// with FNV-1a of the source id, xor the pass number.
fn app_order(id: &str, epoch: u32, slots: usize) -> Vec<usize> {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in id.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let mut random = PseudoRandom::from_seed(hash ^ u64::from(epoch));
    let mut order: Vec<usize> = (0..slots).collect();
    for i in (1..order.len()).rev() {
        let j = random.below(i + 1).unwrap();
        order.swap(i, j);
    }
    order
}

#[test]
fn windows_are_drawn_in_the_order_the_app_draws_them() {
    let mut c = printable();
    let mut random = PseudoRandom::seed_from_u64(5);
    c.rebuild_flat_if_needed();
    let windows = (c.training_tokens() - 9) / 8 + 1;
    for epoch in 0..3 {
        for slot in app_order("a", epoch, windows) {
            let expected = c.flat_cache[slot * 8..slot * 8 + 8].to_vec();
            let inputs = c.sample_batch(1, 8, &mut random).unwrap().inputs;
            assert_eq!(inputs, expected, "pass {epoch}");
        }
    }
}

#[test]
fn a_stored_pair_resumes_at_the_same_window() {
    let mut first = printable();
    let mut random = PseudoRandom::seed_from_u64(5);
    for _ in 0..16 {
        first.sample_batch(1, 8, &mut random).unwrap();
    }
    let (epoch, cursor) = first.window_progress("a").unwrap();
    let mut second = printable();
    second.set_window_progress("a", 8, epoch, cursor).unwrap();
    assert_eq!(second.window_progress("a"), Some((epoch, cursor)));
    let mut other = PseudoRandom::seed_from_u64(99);
    for _ in 0..30 {
        assert_eq!(
            second.sample_batch(1, 8, &mut other).unwrap().inputs,
            first.sample_batch(1, 8, &mut random).unwrap().inputs
        );
    }
}

#[test]
fn stored_progress_is_checked() {
    let mut c = Corpus::new();
    c.upsert("a", &"a".repeat(100), false).unwrap();
    let windows = u32::try_from((c.training_tokens() - 9) / 8 + 1).unwrap();
    assert_eq!(
        c.set_window_progress("b", 8, 0, 0),
        Err(ProgressError::UnknownSource)
    );
    for cursor in [windows + 1, u32::MAX] {
        assert_eq!(
            c.set_window_progress("a", 8, 0, cursor),
            Err(ProgressError::InvalidCursor)
        );
    }
    for context_len in [0, 1_000, usize::MAX] {
        assert_eq!(
            c.set_window_progress("a", context_len, 0, 1),
            Err(ProgressError::InvalidCursor)
        );
    }
    assert!(c.window_progress("a").is_none());
    c.set_window_progress("a", 8, u32::MAX, windows).unwrap();
    assert_eq!(c.window_progress("a"), Some((u32::MAX, windows)));
}

#[test]
fn huge_requests_and_bad_draws_do_not_panic() {
    struct Wild;
    impl RandomSource for Wild {
        fn below(&mut self, _: usize) -> Option<usize> {
            Some(usize::MAX)
        }
        fn unit(&mut self) -> f32 {
            f32::NAN
        }
    }
    impl SeededPseudoRandom for Wild {
        fn from_seed(_: u64) -> Self {
            Wild
        }
    }
    let mut c = Corpus::new();
    c.upsert("a", &"word ".repeat(400), false).unwrap();
    c.upsert("b", &"word ".repeat(400), false).unwrap();
    assert!(c.sample_batch(3, 16, &mut Wild).is_some());
    c.set_weight("a", 2.0);
    assert!(c.sample_batch(3, 16, &mut Wild).is_some());
    assert!(c.sample_batch(1, usize::MAX, &mut Wild).is_none());
    assert!(c.validation_batch(1, usize::MAX).is_none());
    assert!(!c.can_validate(usize::MAX));
}
