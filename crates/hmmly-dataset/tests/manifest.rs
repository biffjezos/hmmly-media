//! Manifest rules and the split.

use std::collections::{BTreeMap, HashSet};

use hmmly_dataset::{
    DATASET_MANIFEST_VERSION, DatasetItem, DatasetManifest, DatasetSplit, assign_splits,
};

fn item(id: &str, split: DatasetSplit, digit: char) -> DatasetItem {
    DatasetItem {
        item_id: id.into(),
        audio_sha256: digit.to_string().repeat(64),
        duration_ms: 180_000,
        sample_rate: 44_100,
        channels: 2,
        split,
        provenance: "archived".into(),
        rights_basis: "CC BY 4.0".into(),
        metadata: BTreeMap::new(),
    }
}

fn artist(item: &mut DatasetItem, name: &str) {
    item.metadata.insert("artist_id".into(), name.into());
}

fn manifest() -> DatasetManifest {
    DatasetManifest {
        manifest_version: DATASET_MANIFEST_VERSION,
        dataset_id: "seed-v1".into(),
        description: "A corpus".into(),
        items: vec![
            item("train", DatasetSplit::Train, 'a'),
            item("validation", DatasetSplit::Validation, 'b'),
            item("test", DatasetSplit::Test, 'c'),
        ],
    }
}

fn refused(change: impl FnOnce(&mut DatasetManifest), reason: &str) {
    let mut value = manifest();
    change(&mut value);
    let error = value.validate_for_training().unwrap_err().to_string();
    assert!(error.contains(reason), "{error}");
}

#[test]
fn every_rule_refuses() {
    manifest().validate_for_training().unwrap();
    refused(|m| m.manifest_version = 2, "Unsupported dataset manifest");
    refused(|m| m.dataset_id = "..".into(), "Dataset ID");
    refused(|m| m.description = " ".into(), "description");
    refused(|m| m.items.clear(), "at least one");
    refused(
        |m| m.items[0].item_id = "a/b".into(),
        "Invalid dataset item ID",
    );
    refused(
        |m| m.items[1].item_id = "train".into(),
        "Duplicate dataset item ID",
    );
    refused(|m| m.items[0].audio_sha256 = "no".into(), "SHA-256");
    refused(|m| m.items[0].duration_ms = 3_600_001, "duration");
    refused(|m| m.items[0].sample_rate = 7_999, "sample rate");
    refused(|m| m.items[0].channels = 3, "channel count");
    refused(|m| m.items[0].provenance.clear(), "provenance");
    refused(|m| m.items[0].rights_basis.clear(), "rights/license");
    refused(
        |m| m.items[1].audio_sha256 = "A".repeat(64),
        "multiple splits",
    );
    refused(
        |m| {
            artist(&mut m.items[0], " X ");
            artist(&mut m.items[1], "x");
        },
        "Artist appears",
    );
    refused(|m| m.items.truncate(2), "test splits");
}

#[test]
fn stored_items_are_kept_and_ids_not_reused() {
    let mut new = manifest();
    new.items = vec![item("two", DatasetSplit::Train, 'b')];
    let mut stored = manifest();
    stored.items = vec![item("one", DatasetSplit::Train, 'a')];
    new.add_stored_items(stored.clone()).unwrap();
    assert_eq!(new.items.len(), 2);
    new.items = vec![item("one", DatasetSplit::Train, 'c')];
    assert!(new.add_stored_items(stored).is_err());
}

#[test]
fn the_split_keeps_artists_together_and_repeats() {
    let mut items: Vec<_> = "abcde"
        .chars()
        .map(|c| item(&c.to_string(), DatasetSplit::Train, c))
        .collect();
    for (item, name) in items.iter_mut().zip([" A ", "a", "b", "c", "d"]) {
        artist(item, name);
    }
    assign_splits(&mut items, "fixture-seed", 0.6, 0.2, 0.2).unwrap();
    assert_eq!(items[0].split, items[1].split);
    // The biggest group is first, so it is trained on.
    assert_eq!(items[0].split, DatasetSplit::Train);
    let present: HashSet<_> = items.iter().map(|i| i.split).collect();
    assert_eq!(present.len(), 3);
    let mut again = items.clone();
    again.reverse();
    assign_splits(&mut again, "fixture-seed", 0.6, 0.2, 0.2).unwrap();
    again.reverse();
    assert_eq!(items, again);
}

#[test]
fn the_split_refuses_bad_requests() {
    let mut items = manifest().items;
    let before = items.clone();
    assert!(assign_splits(&mut items, "seed", 0.7, 0.2, 0.2).is_err());
    assert!(assign_splits(&mut items, " ", 0.8, 0.1, 0.1).is_err());
    assert!(assign_splits(&mut items, "seed", f64::NAN, 0.5, 0.5).is_err());
    assert!(assign_splits(&mut items[..2], "seed", 0.8, 0.1, 0.1).is_err());
    assert_eq!(items, before);
}
