//! `FSDR`: the server's answer to one request.
//!
//! Layout: `FSDR`, version (2), flags (bit 0 depth, bit 1 segmentation), depth
//! side (u16), segmentation width and height (u16, u16), milliseconds spent
//! decoding, on depth and on segmentation (f32 each), then one deflate stream:
//! the depth map (side x side u16, metres x 256, 0 unknown; the difference to
//! the value on the left, all low bytes and then all high bytes) and the class
//! map (width x height u8). Lossless.

use miniz_oxide::deflate::compress_to_vec;
use miniz_oxide::inflate::decompress_to_vec_with_limit;

use crate::{CodecError, LEVEL, four, short, size_at};

/// Depth is sent in units of 1/256 m: 4 mm steps, 255 m at most.
pub const DEPTH_UNIT: f32 = 256.0;
/// Longest side of a map, that of the largest picture a request can hold.
pub const MAX_SIDE: usize = crate::picture::MAX_SIDE;

const MAGIC: &[u8; 4] = b"FSDR";
const VERSION: u8 = 2;
const HEAD: usize = 4 + 1 + 1 + 2 + 2 + 2 + 12;
const DEPTH: u8 = 1;
const SEG: u8 = 2;

/// What the server found.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Reply {
    /// Side of the square depth map and its values in 1/256 m.
    pub depth: Option<(usize, Vec<u16>)>,
    /// Width, height and the class of each pixel.
    pub seg: Option<(usize, usize, Vec<u8>)>,
    /// Milliseconds spent decoding the pictures.
    pub ms_decode: f32,
    /// Milliseconds spent on depth.
    pub ms_depth: f32,
    /// Milliseconds spent on segmentation.
    pub ms_seg: f32,
}

/// Metres to the transmitted unit, clamped to what fits; not a number and
/// negative values become 0, unknown.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the value is positive and at most u16::MAX; `as` rounds nothing further"
)]
pub fn quantise(metres: f32) -> u16 {
    if metres.is_nan() || metres <= 0.0 {
        0
    } else {
        (metres * DEPTH_UNIT).round().min(65535.0) as u16
    }
}

/// Values in a `w` x `h` map, after checking the sides.
fn area(w: usize, h: usize) -> Result<usize, CodecError> {
    if w > MAX_SIDE || h > MAX_SIDE {
        Err(CodecError::new(format!(
            "a map of {w} x {h} is larger than {MAX_SIDE} on a side"
        )))
    } else {
        Ok(w * h)
    }
}

/// The answer as bytes.
///
/// # Errors
///
/// A map that does not have the values its size says, or a side above
/// [`MAX_SIDE`].
pub fn encode(reply: &Reply) -> Result<Vec<u8>, CodecError> {
    let (side, depth): (usize, &[u16]) = reply.depth.as_ref().map_or((0, &[]), |d| (d.0, &d.1));
    if depth.len() != area(side, side)? {
        return Err(CodecError::new(format!(
            "the depth map has {} values for a side of {side}",
            depth.len()
        )));
    }
    let (w, h, seg): (usize, usize, &[u8]) =
        reply.seg.as_ref().map_or((0, 0, &[]), |s| (s.0, s.1, &s.2));
    if seg.len() != area(w, h)? {
        return Err(CodecError::new(format!(
            "the class map has {} values for {w} x {h} pixels",
            seg.len()
        )));
    }
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.push(VERSION);
    let flag = |present: bool, bit: u8| if present { bit } else { 0 };
    out.push(flag(reply.depth.is_some(), DEPTH) | flag(reply.seg.is_some(), SEG));
    for n in [side, w, h] {
        out.extend_from_slice(&short(n)?);
    }
    for ms in [reply.ms_decode, reply.ms_depth, reply.ms_seg] {
        out.extend_from_slice(&ms.to_le_bytes());
    }
    let delta: Vec<[u8; 2]> = depth
        .iter()
        .enumerate()
        .map(|(i, &value)| {
            let left = if i % side == 0 { 0 } else { depth[i - 1] };
            value.wrapping_sub(left).to_le_bytes()
        })
        .collect();
    let mut raw = Vec::with_capacity(depth.len() * 2 + seg.len());
    raw.extend(delta.iter().map(|v| v[0]));
    raw.extend(delta.iter().map(|v| v[1]));
    raw.extend_from_slice(seg);
    out.extend_from_slice(&compress_to_vec(&raw, LEVEL));
    Ok(out)
}

/// The answer in `b`.
///
/// # Errors
///
/// Bytes that are not a whole, sound answer.
pub fn decode(b: &[u8]) -> Result<Reply, CodecError> {
    if b.len() < HEAD || &b[..4] != MAGIC {
        return Err(CodecError::new(
            "this is not an answer of the compute server",
        ));
    }
    if b[4] != VERSION {
        return Err(CodecError::new(format!(
            "the server answers in format {}, this page reads format {VERSION}",
            b[4]
        )));
    }
    let flags = b[5];
    if flags & !(DEPTH | SEG) != 0 {
        return Err(CodecError::new(format!("unknown answer flags {flags}")));
    }
    let side = size_at(b, 6);
    let (w, h) = (size_at(b, 8), size_at(b, 10));
    let has_depth = flags & DEPTH != 0;
    let has_seg = flags & SEG != 0;
    let dn = if has_depth { area(side, side)? } else { 0 };
    let sn = if has_seg { area(w, h)? } else { 0 };
    let want = dn * 2 + sn;
    let raw = decompress_to_vec_with_limit(&b[HEAD..], want)
        .map_err(|e| CodecError::new(format!("the answer's data is damaged: {:?}", e.status)))?;
    if raw.len() != want {
        return Err(CodecError::new(format!(
            "the answer holds {} bytes of data, its header says {want}",
            raw.len()
        )));
    }
    let depth = has_depth.then(|| {
        let (low, high) = raw[..dn * 2].split_at(dn);
        let mut values: Vec<u16> = Vec::with_capacity(dn);
        for i in 0..dn {
            let left = if i % side == 0 { 0 } else { values[i - 1] };
            values.push(u16::from_le_bytes([low[i], high[i]]).wrapping_add(left));
        }
        (side, values)
    });
    let seg = has_seg.then(|| (w, h, raw[dn * 2..].to_vec()));
    let ms = |at: usize| f32::from_le_bytes(four(b, at));
    Ok(Reply {
        depth,
        seg,
        ms_decode: ms(12),
        ms_depth: ms(16),
        ms_seg: ms(20),
    })
}
