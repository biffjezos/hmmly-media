//! Reading JPEG, PNG and WebP files.

use std::io::Cursor;

use hmmly_image::decode::{DecodeError, Format, MAX_SIDE, Picture, decode_picture};
use image::{ImageFormat, RgbImage};

fn gradient(width: u32, height: u32) -> RgbImage {
    RgbImage::from_fn(width, height, |x, y| {
        let part = |v: u32| u8::try_from(v % 256).unwrap();
        image::Rgb([part(x * 7), part(y * 5), part((x + y) * 3)])
    })
}

fn encoded(picture: &RgbImage, format: ImageFormat) -> Vec<u8> {
    let mut bytes = Cursor::new(Vec::new());
    picture.write_to(&mut bytes, format).unwrap();
    bytes.into_inner()
}

/// A baseline JPEG of `side` x `side` mid-grey pixels in `components` channels,
/// with a header that may claim another size.
fn jpeg(width: u16, height: u16, components: u8) -> Vec<u8> {
    let mut out = vec![0xFF, 0xD8, 0xFF, 0xDB, 0, 67, 0];
    out.extend_from_slice(&[1; 64]);
    // One code of one bit in each table: a zero difference, the end of a block.
    for class in [0x00, 0x10] {
        out.extend_from_slice(&[0xFF, 0xC4, 0, 20, class, 1]);
        out.extend_from_slice(&[0; 15]);
        out.push(0);
    }
    out.extend_from_slice(&[0xFF, 0xC0, 0, 8 + 3 * components, 8]);
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&width.to_be_bytes());
    out.push(components);
    for id in 1..=components {
        out.extend_from_slice(&[id, 0x11, 0]);
    }
    out.extend_from_slice(&[0xFF, 0xDA, 0, 6 + 2 * components, components]);
    for id in 1..=components {
        out.extend_from_slice(&[id, 0]);
    }
    out.extend_from_slice(&[0, 63, 0]);
    out.push(if components == 1 { 0x3F } else { 0x03 });
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

fn chunk(out: &mut Vec<u8>, kind: [u8; 4], data: &[u8]) {
    out.extend_from_slice(&u32::try_from(data.len()).unwrap().to_be_bytes());
    let start = out.len();
    out.extend_from_slice(&kind);
    out.extend_from_slice(data);
    let mut crc = u32::MAX;
    for byte in &out[start..] {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 * (crc & 1));
        }
    }
    out.extend_from_slice(&(!crc).to_be_bytes());
}

/// The header of an RGB PNG of this size, with no pixels.
fn png_claiming(width: u32, height: u32) -> Vec<u8> {
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut header = width.to_be_bytes().to_vec();
    header.extend_from_slice(&height.to_be_bytes());
    header.extend_from_slice(&[8, 2, 0, 0, 0]);
    chunk(&mut out, *b"IHDR", &header);
    chunk(&mut out, *b"IDAT", &[]);
    chunk(&mut out, *b"IEND", &[]);
    out
}

fn webp(kind: [u8; 4], data: &[u8]) -> Vec<u8> {
    let size = u32::try_from(data.len()).unwrap();
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(size + 12 + size % 2).to_le_bytes());
    out.extend_from_slice(b"WEBP");
    out.extend_from_slice(&kind);
    out.extend_from_slice(&size.to_le_bytes());
    out.extend_from_slice(data);
    out.resize(out.len() + data.len() % 2, 0);
    out
}

/// The header of a lossless WebP of this size, with no pixels.
fn lossless_webp_claiming(width: u32, height: u32) -> Vec<u8> {
    let mut data = vec![0x2F];
    data.extend_from_slice(&((width - 1) | ((height - 1) << 14)).to_le_bytes());
    data.extend_from_slice(&[0; 3]);
    webp(*b"VP8L", &data)
}

/// The header of a lossy WebP of this size, with no pixels.
fn lossy_webp_claiming(width: u16, height: u16) -> Vec<u8> {
    let mut data = vec![0x10, 0x02, 0x00, 0x9D, 0x01, 0x2A];
    data.extend_from_slice(&width.to_le_bytes());
    data.extend_from_slice(&height.to_le_bytes());
    data.extend_from_slice(&[0; 32]);
    webp(*b"VP8 ", &data)
}

fn assert_grey(picture: &Picture, width: usize, height: usize) {
    assert_eq!((picture.width, picture.height), (width, height));
    assert_eq!(picture.rgba, [128, 128, 128, 255].repeat(width * height));
}

#[test]
fn png_and_lossless_webp_come_back_exactly() {
    let picture = gradient(61, 37);
    for format in [ImageFormat::Png, ImageFormat::WebP] {
        let out = decode_picture(&encoded(&picture, format)).unwrap();
        assert_eq!((out.width, out.height), (61, 37));
        let expected: Vec<u8> = picture
            .pixels()
            .flat_map(|p| [p.0[0], p.0[1], p.0[2], 255])
            .collect();
        assert_eq!(out.rgba, expected, "{format:?}");
    }
}

#[test]
fn jpeg_is_read() {
    assert_grey(&decode_picture(&jpeg(8, 8, 3)).unwrap(), 8, 8);
    assert_grey(&decode_picture(&jpeg(5, 3, 3)).unwrap(), 5, 3);
}

#[test]
fn other_formats_are_unsupported() {
    let error = decode_picture(b"GIF89a....").unwrap_err();
    assert_eq!(
        error,
        DecodeError::Unsupported {
            head: b"GIF8".to_vec(),
            len: 10
        }
    );
    assert!(error.to_string().contains("47 49 46 38"), "{error}");
    let error = decode_picture(&[]).unwrap_err();
    assert!(error.to_string().contains("nothing"), "{error}");
}

#[test]
fn cut_off_files_are_invalid_and_name_their_format() {
    for (bytes, expected) in [
        (&[0xFF, 0xD8, 0xFF, 0xE0, 0, 4][..], Format::Jpeg),
        (&[0x89, b'P', b'N', b'G', 13, 10, 26, 10, 0, 0], Format::Png),
        (b"RIFF\x10\0\0\0WEBPVP8 ", Format::Webp),
    ] {
        match decode_picture(bytes).unwrap_err() {
            DecodeError::Invalid { format, .. } => assert_eq!(format, expected),
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn a_small_file_claiming_a_huge_size_is_refused_for_every_format() {
    let over = MAX_SIDE + 1;
    let short = u16::try_from(over).unwrap();
    for (bytes, expected) in [
        (jpeg(short, 1, 3), Format::Jpeg),
        (jpeg(1, short, 3), Format::Jpeg),
        (jpeg(u16::MAX, u16::MAX, 3), Format::Jpeg),
        (png_claiming(over, 1), Format::Png),
        (png_claiming(1, over), Format::Png),
        (png_claiming(70_000, 70_000), Format::Png),
        (lossless_webp_claiming(over, 1), Format::Webp),
        (lossless_webp_claiming(1, over), Format::Webp),
        (lossless_webp_claiming(16_384, 16_384), Format::Webp),
        (lossy_webp_claiming(short, 1), Format::Webp),
        (lossy_webp_claiming(16_383, 16_383), Format::Webp),
    ] {
        assert!(bytes.len() < 200);
        assert_eq!(
            decode_picture(&bytes),
            Err(DecodeError::TooLarge { format: expected }),
            "{bytes:?}"
        );
    }
}

/// The largest side passes the size check; the missing pixels are what is
/// wrong then.
#[test]
fn the_largest_size_is_not_too_large() {
    for bytes in [
        png_claiming(MAX_SIDE, MAX_SIDE),
        lossless_webp_claiming(MAX_SIDE, MAX_SIDE),
    ] {
        assert!(matches!(
            decode_picture(&bytes),
            Err(DecodeError::Invalid { .. })
        ));
    }
}

#[test]
fn damaged_files_are_errors_or_pictures_never_panics() {
    let picture = gradient(23, 17);
    let files = [
        jpeg(16, 16, 3),
        encoded(&picture, ImageFormat::Png),
        encoded(&picture, ImageFormat::WebP),
    ];
    for file in files {
        for end in 0..file.len() {
            let _ = decode_picture(&file[..end]);
        }
        for at in 0..file.len() {
            for value in [0x00, 0x01, 0x7F, 0x80, 0xFF, file[at] ^ 0x10] {
                let mut damaged = file.clone();
                damaged[at] = value;
                let _ = decode_picture(&damaged);
            }
        }
    }
}
