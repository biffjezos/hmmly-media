//! `FSDT`: one training pair of the cleaning network, page to server. A request
//! is one or more pairs one after the other.
//!
//! Layout: `FSDT`, version (2), far (0 or 1: made from the two oldest pictures
//! only), width (u16), height (u16), length of the compressed body (u32), then
//! the body: nine planes (render R, G, B, alpha, depth, truth R, G, B, truth
//! depth), each as prediction residuals, deflated together. Lossless.

use miniz_oxide::deflate::compress_to_vec;
use miniz_oxide::inflate::decompress_to_vec_with_limit;

use crate::planes::{residuals, restore};
use crate::{CodecError, LEVEL, four, length, short, size_at};

const MAGIC: &[u8; 4] = b"FSDT";
/// Version of the format.
pub const VERSION: u8 = 2;
const HEAD: usize = 4 + 1 + 1 + 2 + 2 + 4;
/// Side of the patches the network trains on; a pair is at least this large.
pub const PATCH: usize = 64;
/// Longest side a pair may have.
pub const MAX_SIDE: usize = 512;
const PLANES: usize = 9;

/// One decoded training pair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pair {
    /// Made from the two oldest pictures only.
    pub far: bool,
    /// Pixels in a row.
    pub w: usize,
    /// Rows.
    pub h: usize,
    /// RGBA, alpha 0 where nothing landed.
    pub render: Vec<u8>,
    /// One byte a pixel.
    pub depth: Vec<u8>,
    /// RGBD: the real picture and its depth.
    pub truth: Vec<u8>,
}

fn fits(w: usize, h: usize) -> bool {
    w >= PATCH && h >= PATCH && w <= MAX_SIDE && h <= MAX_SIDE
}

/// One pair as bytes.
///
/// # Errors
///
/// A size or buffers the format does not take.
pub fn encode(
    far: bool,
    (w, h): (usize, usize),
    render: &[u8],
    depth: &[u8],
    truth: &[u8],
) -> Result<Vec<u8>, CodecError> {
    if !fits(w, h) {
        return Err(CodecError::new(format!(
            "a pair of {w} x {h} pixels does not fit (at least {PATCH}, at most {MAX_SIDE} on each side)"
        )));
    }
    let n = w * h;
    if render.len() != n * 4 || depth.len() != n || truth.len() != n * 4 {
        return Err(CodecError::new(format!(
            "the pair's planes have {} / {} / {} bytes, {} / {} / {} expected for {w} x {h}",
            render.len(),
            depth.len(),
            truth.len(),
            n * 4,
            n,
            n * 4
        )));
    }
    let mut res = Vec::with_capacity(PLANES * n);
    let channel =
        |of: &[u8], c: usize| -> Vec<u8> { of.iter().skip(c).step_by(4).copied().collect() };
    for c in 0..4 {
        residuals(w, h, &channel(render, c), &mut res);
    }
    residuals(w, h, depth, &mut res);
    for c in 0..4 {
        residuals(w, h, &channel(truth, c), &mut res);
    }
    let body = compress_to_vec(&res, LEVEL);
    let mut out = Vec::with_capacity(HEAD + body.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&[VERSION, u8::from(far)]);
    out.extend_from_slice(&short(w)?);
    out.extend_from_slice(&short(h)?);
    out.extend_from_slice(&length(body.len())?);
    out.extend_from_slice(&body);
    Ok(out)
}

/// The first pair of `b` and how many bytes it took.
///
/// # Errors
///
/// Bytes that are not a whole, sound pair.
pub fn decode_one(b: &[u8]) -> Result<(Pair, usize), CodecError> {
    if b.len() < HEAD || &b[..4] != MAGIC {
        return Err(CodecError::new(
            "this is not a training pair (it does not start with FSDT)",
        ));
    }
    if b[4] != VERSION {
        return Err(CodecError::new(format!(
            "the pair is in format {}, this server reads format {VERSION}",
            b[4]
        )));
    }
    let far = match b[5] {
        0 => false,
        1 => true,
        v => {
            return Err(CodecError::new(format!(
                "the far flag of the pair is {v} (0 or 1)"
            )));
        }
    };
    let (w, h) = (size_at(b, 6), size_at(b, 8));
    let n = usize::try_from(u32::from_le_bytes(four(b, 10))).unwrap_or(usize::MAX);
    if !fits(w, h) {
        return Err(CodecError::new(format!(
            "a pair of {w} x {h} pixels is not accepted (at least {PATCH}, at most {MAX_SIDE} on each side)"
        )));
    }
    if b.len() - HEAD < n {
        return Err(CodecError::new(format!(
            "the pair is cut off: its header says {n} bytes of data, {} arrived",
            b.len() - HEAD
        )));
    }
    let px = w * h;
    let res = decompress_to_vec_with_limit(&b[HEAD..HEAD + n], PLANES * px)
        .map_err(|e| CodecError::new(format!("the pair's data is damaged: {:?}", e.status)))?;
    if res.len() != PLANES * px {
        return Err(CodecError::new(format!(
            "the pair's data has {} bytes, {} are needed for {w} x {h}",
            res.len(),
            PLANES * px
        )));
    }
    let planes: Vec<Vec<u8>> = res.chunks_exact(px).map(|r| restore(w, h, r)).collect();
    let interleave =
        |first: usize| -> Vec<u8> { (0..px * 4).map(|i| planes[first + i % 4][i / 4]).collect() };
    let pair = Pair {
        far,
        w,
        h,
        render: interleave(0),
        depth: planes[4].clone(),
        truth: interleave(5),
    };
    Ok((pair, HEAD + n))
}

/// Every pair of a request body, in order, at most `max` of them: a few bytes
/// can stand for a large pair, so say how many the request may hold.
///
/// # Errors
///
/// An empty body, more than `max` pairs, or bytes that are not pairs.
pub fn decode_all(mut b: &[u8], max: usize) -> Result<Vec<Pair>, CodecError> {
    if b.is_empty() {
        return Err(CodecError::new(
            "the body is empty: send one or more training pairs (FSDT)",
        ));
    }
    let mut pairs = Vec::new();
    while !b.is_empty() {
        if pairs.len() >= max {
            return Err(CodecError::new(format!(
                "the body holds more than {max} pairs"
            )));
        }
        let (pair, used) =
            decode_one(b).map_err(|e| CodecError::new(format!("pair {}: {e}", pairs.len() + 1)))?;
        pairs.push(pair);
        b = &b[used..];
    }
    Ok(pairs)
}
