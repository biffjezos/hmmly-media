//! The ring, the split, crops and batches.

use hmmly_pairs::{
    BATCH, CH_IN, CH_IN_DIFF, CH_IN_V1, GAP, MIN_TRAIN, NGROUPS, PATCH, Pair, PairError, Pairs,
    T_MAX, T_MIN, alpha_bar, alpha_of, group_of, is_test, near_test, next_batch, pixel_input,
    put_crop,
};
use hmmly_pseudorandom::PseudoRandom;

const SEED: u64 = 7;

fn byte(value: usize) -> u8 {
    u8::try_from(value % 256).unwrap()
}

/// A pair of a simple world: the truth is the render with a fixed colour shift
/// and holes filled with a constant.
fn synthetic(k: usize, width: usize, height: usize) -> Pair {
    let mut render = vec![0; width * height * 4];
    let mut truth = vec![0; width * height * 4];
    for i in 0..width * height {
        let (x, y) = (i % width, i / width);
        let v = byte((x * 3 + y * 2) % 200);
        if !(x / 8 + y / 8 + k).is_multiple_of(5) {
            render[i * 4..i * 4 + 4].copy_from_slice(&[v, v / 2, 40, alpha_of(k % NGROUPS)]);
        }
        truth[i * 4..i * 4 + 4].copy_from_slice(&[v.saturating_add(30), v / 2, 70, 130]);
    }
    Pair {
        far: false,
        w: width,
        h: height,
        render,
        depth: vec![100; width * height],
        truth,
    }
}

fn filled(count: usize) -> Pairs {
    let mut pairs = Pairs::new(usize::MAX);
    for k in 0..count {
        pairs.add(synthetic(k, 80, 70)).unwrap();
    }
    pairs
}

#[test]
fn held_out_pairs_and_their_neighbours_are_not_trained_on() {
    for seq in 0..400_u64 {
        if is_test(seq) {
            assert!(near_test(seq));
        }
        if !near_test(seq) {
            for d in 0..=GAP {
                assert!(!is_test(seq + d) && (seq < d || !is_test(seq - d)));
            }
        }
    }
    assert_eq!((0..1000_u64).filter(|s| is_test(*s)).count(), 200);
    let _ = near_test(u64::MAX);
}

#[test]
fn the_ring_drops_the_oldest_and_refuses_pairs_that_do_not_fit() {
    let mut pairs = Pairs::new(3 * 64 * 64 * 9);
    for _ in 0..5 {
        pairs.add(synthetic(0, 64, 64)).unwrap();
    }
    assert_eq!(pairs.samples().len(), 3);
    assert_eq!(pairs.samples().front().map(|s| s.seq), Some(2));
    assert_eq!(pairs.bytes(), 3 * 64 * 64 * 9);

    let mut short = synthetic(0, 64, 64);
    short.render.truncate(10);
    let small = synthetic(0, 32, 64);
    let mut huge = synthetic(0, 64, 64);
    huge.w = usize::MAX;
    for bad in [short, small, huge] {
        assert_eq!(pairs.add(bad), Err(PairError::Pair));
    }
    assert_eq!(pairs.seq(), 5);
    pairs.clear();
    assert_eq!((pairs.counts(), pairs.bytes()), ((0, 0, 0), 0));
}

#[test]
fn a_pixel_says_its_colour_hole_depth_and_kind() {
    let pair = Pair {
        far: false,
        w: 2,
        h: 1,
        render: vec![10, 20, 30, alpha_of(2), 1, 2, 3, 0],
        depth: vec![40, 50],
        truth: vec![0; 8],
    };
    let seen = pixel_input(&pair, 0).unwrap();
    assert_eq!(seen[CH_IN_V1..], [0.0, 0.0, 1.0, 0.0]);
    assert!((seen[3] - 1.0).abs() < f32::EPSILON);
    let hole = pixel_input(&pair, 1).unwrap();
    assert!(hole[CH_IN_V1..].iter().all(|v| v.abs() < f32::EPSILON));
    assert!(hole[3].abs() < f32::EPSILON);
    for i in [2, usize::MAX] {
        assert_eq!(pixel_input(&pair, i), None);
    }
    for g in 0..NGROUPS {
        assert_eq!(group_of(alpha_of(g)), Some(g));
    }
    assert_eq!((group_of(0), group_of(255)), (None, None));
}

#[test]
fn crops_outside_and_buffers_too_short_are_errors() {
    let pair = synthetic(0, 80, 70);
    let area = PATCH * PATCH;
    let (mut input, mut target) = (vec![0.0; CH_IN * area], vec![0.0; 4 * area]);
    let mut put = |crop, slot, channels| {
        put_crop(&pair, crop, false, slot, channels, &mut input, &mut target)
    };
    assert_eq!(put((16, 6), 0, (CH_IN, 4)), Ok(()));
    for crop in [(17, 0), (0, 7), (usize::MAX, 0)] {
        assert_eq!(put(crop, 0, (CH_IN, 4)), Err(PairError::Crop));
    }
    for slot in [1, usize::MAX] {
        assert_eq!(put((0, 0), slot, (CH_IN, 4)), Err(PairError::Buffer));
    }
    for (cin, co) in [
        (0, 4),
        (10, 4),
        (usize::MAX, 4),
        (CH_IN, 5),
        (CH_IN_DIFF, 3),
    ] {
        assert_eq!(
            put((0, 0), 0, (cin, co)),
            Err(PairError::Channels { cin, co })
        );
    }
}

#[test]
fn too_few_pairs_give_no_batch() {
    let mut rng = PseudoRandom::seed_from_u64(SEED);
    // Pairs 77 and after are held out or next to held-out ones.
    let pairs = filled(MIN_TRAIN - 1);
    assert_eq!(next_batch(&pairs, &mut rng, (CH_IN, 4)), Ok(None));
    assert_eq!(rng.next_u64(), PseudoRandom::seed_from_u64(SEED).next_u64());
    assert!(next_batch(&pairs, &mut rng, (CH_IN, 9)).is_err());
}

#[test]
fn a_diffusion_batch_has_the_clean_target_noise_and_level() {
    let pairs = filled(110);
    let mut rng = PseudoRandom::seed_from_u64(SEED);
    let batch = next_batch(&pairs, &mut rng, (CH_IN_DIFF, 4))
        .unwrap()
        .unwrap();
    let area = PATCH * PATCH;
    assert_eq!(batch.input.len(), BATCH * CH_IN_DIFF * area);
    for slot in 0..BATCH {
        let level = batch.input[(slot * CH_IN_DIFF + CH_IN + 4) * area] + 0.5;
        assert!((T_MIN..=T_MAX).contains(&level), "level {level}");
        let (signal, noise) = (alpha_bar(level).sqrt(), (1.0 - alpha_bar(level)).sqrt());
        let mut variance = 0.0;
        for c in 0..4 {
            for o in 0..area {
                let clean = batch.target[(slot * 4 + c) * area + o];
                assert!((-1.0..=1.0).contains(&clean));
                let sent = batch.input[(slot * CH_IN_DIFF + CH_IN + c) * area + o];
                let left = (sent - signal * clean) / noise.max(1e-3);
                variance += left * left / 16_384.0;
            }
        }
        assert!((0.8..1.25).contains(&variance), "noise variance {variance}");
    }
}

fn hash<'a>(values: impl Iterator<Item = &'a f32>) -> u64 {
    values
        .flat_map(|v| v.to_bits().to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        })
}

/// Hashes of what the code this crate was moved from writes for the same crops:
/// a network sees a pair the same way as before.
#[test]
fn crops_are_bit_identical_to_the_original() {
    let area = PATCH * PATCH;
    for (cin, co, expected) in [
        (CH_IN, 3, 0x4988_45e4_ad08_5f4e_u64),
        (CH_IN, 4, 0x4ac0_ae68_7762_ff4e),
    ] {
        let (mut input, mut target) = (vec![0.0; 3 * cin * area], vec![0.0; 3 * co * area]);
        for (slot, (crop, flip)) in [((0, 0), false), ((16, 6), true), ((5, 3), false)]
            .into_iter()
            .enumerate()
        {
            let pair = synthetic(slot, 80, 70);
            put_crop(&pair, crop, flip, slot, (cin, co), &mut input, &mut target).unwrap();
        }
        assert_eq!(hash(input.iter().chain(&target)), expected, "{co}");
    }
}

/// The batches of a seed stay what they are.
#[test]
fn batches_of_a_seed_do_not_change() {
    let pairs = filled(110);
    for (channels, expected) in [
        ((CH_IN, 3), 0xf57b_ca61_af6d_481d_u64),
        ((CH_IN_DIFF, 4), 0x85a8_7c63_3ad0_7d47),
    ] {
        let mut rng = PseudoRandom::seed_from_u64(SEED);
        let batch = next_batch(&pairs, &mut rng, channels).unwrap().unwrap();
        assert_eq!(
            hash(batch.input.iter().chain(&batch.target)),
            expected,
            "{channels:?}"
        );
    }
}
