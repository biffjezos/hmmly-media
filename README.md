# hmmly-media

Media preprocessing libraries of the hmmly consolidation: audio decoding,
resampling and codecs, document extraction, later video. Models live in
`hmmly-ml`.

| Crate | Status |
|---|---|
| `hmmly-audio` | streaming resampling, mono to stereo, `EnCodec` 48 kHz framing, WAV output, the `FMSKPCM1` upload format, file decoding (feature `decode`: WAV, FLAC, MP3, Ogg Vorbis, AAC and MP4/M4A; whether a file holds video; copying a video's AAC track), EnCodec input conversion, spectrograms (whole or piece by piece) |
| `hmmly-codec-tokens` | the `FSCODEC1` token file and its training chunks |
| `hmmly-dataset` | audio dataset manifest, file name parsing, train/validation/test split, conditioning |
| `hmmly-pseudorandom` | repeatable pseudo-random numbers, never for secrets (see below) |
| `hmmly-corpus` | training corpus: sources, held-out split, batches, statistics |
| `hmmly-doc` | document type detection and plain text preparation; a whole document (PDF, web page, text in any character set) as plain text (feature `document`) |
| `hmmly-docfile` | URL lists and saved training documents |
| `hmmly-image` | pictures: area resize, network input planes, black bars; feature `decode`: JPEG, PNG, WebP |
| `hmmly-library` | a file of preprocessed recordings (metadata and codec tokens): write, load piece by piece, check what is already in it |
| `hmmly-wire` | byte formats between a page and its compute server |
| `hmmly-pairs` | training pairs of the cleaning network: ring, held-out split, crops, batches |
| `hmmly-instruct` | instruction format for training and prompting, examples from text |
| `hmmly-text` | HTML stripping, Gutenberg licence cut, whitespace cleanup, screenplay line detection, source classification, checks of generated text |
| `hmmly-tokenizer` | BPE and unigram tokenizers |

No license has been chosen yet. The crates are not published to a registry.

## Checks

CI runs the steps in `.github/workflows/ci.yml`.

## Pseudo-random numbers are not secrets

`hmmly-pseudorandom` computes a fixed sequence from a seed: the same seed gives
the same numbers everywhere.

| | |
|---|---|
| Use it for | shuffling, sampling, initial weights, repeatable tests and training |
| Not secure | the seed or some output is enough to compute the rest |
| Secrets | passwords, keys, tokens and nonces use the operating system's source (`hmmly-security`) |
