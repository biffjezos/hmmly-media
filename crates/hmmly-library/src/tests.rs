use hmmly_codec_tokens::Segment;

use super::*;

fn entry(source: char, preprocessing: &str) -> Entry {
    Entry {
        source_sha256: source.to_string().repeat(64),
        preprocessing: preprocessing.to_owned(),
        filename: "a - b.wav".to_owned(),
        artist: "a".to_owned(),
        title: "b".to_owned(),
        split: DatasetSplit::Train,
        duration_ms: 1000,
        sample_rate: 48_000,
        channels: 2,
        provenance: "own".to_owned(),
        rights_basis: "owner".to_owned(),
        metadata: BTreeMap::from([("artist_id".to_owned(), "a".to_owned())]),
    }
}

fn tokens(first: u16) -> TokenFile {
    TokenFile {
        sample_count: 48_000,
        segments: vec![Segment {
            scale: 0.5,
            frames: vec![[first, 1, 2, 3]; 5],
        }],
    }
}

/// Load a whole file the way a caller does, piece by piece.
fn load(file: &[u8]) -> Result<(String, Index), LibraryError> {
    let (name, header_len) = read_header(&file[..file.len().min(MAX_HEADER_BYTES)])?;
    let mut index = Index::new(header_len);
    while index.end() < file.len() as u64 {
        let at = usize::try_from(index.end()).map_err(|_| LibraryError::Truncated)?;
        let (start, rest) = file[at..]
            .split_first_chunk::<4>()
            .ok_or(LibraryError::Truncated)?;
        let metadata = rest
            .get(..metadata_len(*start)?)
            .ok_or(LibraryError::Truncated)?;
        index.add(Stored::read(metadata)?)?;
    }
    index.finish(file.len() as u64)?;
    Ok((name, index))
}

fn piece(file: &[u8], range: std::ops::Range<u64>) -> &[u8] {
    let at = |n| usize::try_from(n).unwrap();
    &file[at(range.start)..at(range.end)]
}

fn library() -> Vec<u8> {
    let mut file = header("mine").unwrap();
    file.extend(record(&entry('a', "v1"), &tokens(7)).unwrap());
    file.extend(record(&entry('b', "v1"), &tokens(8)).unwrap());
    file
}

#[test]
fn a_library_is_written_loaded_added_to_and_cut_down() {
    let mut file = library();
    let (name, index) = load(&file).unwrap();
    assert_eq!(name, "mine");
    assert_eq!(index.records().len(), 2);
    let second = &index.records()[1];
    assert_eq!(second.stored.entry(), &entry('b', "v1"));
    let read = second.stored.tokens(piece(&file, second.tokens())).unwrap();
    assert_eq!(read, tokens(8));

    let a = "a".repeat(64);
    assert_eq!(index.presence(&a, "v1"), Presence::Present);
    assert_eq!(index.presence(&a, "v2"), Presence::OtherPreprocessing);
    assert_eq!(index.presence(&"c".repeat(64), "v1"), Presence::Absent);

    file.extend(record(&entry('a', "v2"), &tokens(9)).unwrap());
    let (_, index) = load(&file).unwrap();
    assert_eq!(index.records().len(), 3);

    let mut without_first = header("mine").unwrap();
    for placed in &index.records()[1..] {
        without_first.extend_from_slice(piece(&file, placed.record()));
    }
    let (_, index) = load(&without_first).unwrap();
    assert_eq!(index.presence(&a, "v1"), Presence::OtherPreprocessing);
}

#[test]
fn a_cut_off_file_is_refused_wherever_it_is_cut() {
    let file = library();
    let (_, index) = load(&file).unwrap();
    let whole = [
        read_header(&file).unwrap().1 as u64,
        index.records()[0].record().end,
    ];
    for length in 0..file.len() {
        let result = load(&file[..length]);
        // A cut between records leaves a shorter library.
        assert_eq!(result.is_ok(), whole.contains(&(length as u64)), "{length}");
    }
    let mut longer = file;
    longer.push(0);
    assert!(matches!(load(&longer), Err(LibraryError::Truncated)));
}

#[test]
fn claimed_sizes_are_bounded() {
    let long = |n: usize| [&MAGIC[..], &u32::try_from(n).unwrap().to_le_bytes()].concat();
    for length in [0, MAX_NAME_BYTES + 1, u32::MAX as usize] {
        assert!(matches!(
            read_header(&long(length)),
            Err(LibraryError::Name)
        ));
    }
    assert!(header(&"n".repeat(MAX_NAME_BYTES + 1)).is_err());
    assert!(header("").is_err());
    let over = u32::try_from(MAX_METADATA_BYTES + 1).unwrap();
    for length in [0, over, u32::MAX] {
        assert!(metadata_len(length.to_le_bytes()).is_err());
    }
    assert!(Stored::read(&vec![b' '; MAX_METADATA_BYTES + 1]).is_err());
    let huge = Metadata {
        entry: entry('a', "v1"),
        tokens_len: MAX_TOKEN_BYTES + 1,
        tokens_sha256: "0".repeat(64),
    };
    let huge = serde_json::to_vec(&huge).unwrap();
    assert!(matches!(Stored::read(&huge), Err(LibraryError::TooLarge)));
    let mut long_text = entry('a', "v1");
    long_text.title = "t".repeat(MAX_METADATA_BYTES);
    assert!(record(&long_text, &tokens(1)).is_err());
}

#[test]
fn damaged_and_unexpected_content_is_refused() {
    let file = library();
    let (_, index) = load(&file).unwrap();
    let first = &index.records()[0];
    let mut bytes = piece(&file, first.tokens()).to_vec();
    *bytes.last_mut().unwrap() ^= 1;
    assert!(matches!(
        first.stored.tokens(&bytes),
        Err(LibraryError::Digest)
    ));
    assert!(matches!(
        first.stored.tokens(&bytes[1..]),
        Err(LibraryError::Digest)
    ));

    for wrong in [entry('A', "v1"), entry('a', ""), entry('g', "v1")] {
        assert!(record(&wrong, &tokens(1)).is_err());
    }
    let metadata = &piece(&file, first.record())[4..];
    let length = metadata_len(*piece(&file, first.record()).first_chunk().unwrap()).unwrap();
    let text = std::str::from_utf8(&metadata[..length]).unwrap();
    let unknown = text.replacen('{', "{\"x\":1,", 1);
    assert!(Stored::read(unknown.as_bytes()).is_err());

    let mut twice = file.clone();
    twice.extend_from_slice(piece(&file, first.record()));
    assert!(matches!(load(&twice), Err(LibraryError::Duplicate)));
    assert!(matches!(read_header(b"FSLIB001"), Err(LibraryError::Magic)));
}

#[test]
fn an_entry_is_a_dataset_item() {
    let item = entry('a', "v1").item("one".to_owned());
    assert_eq!(item.audio_sha256, "a".repeat(64));
    assert_eq!(item.metadata["artist_id"], "a");
}
