//! `FSDP`: a picture at the size a network takes, page to server. A request is
//! one or more pictures one after the other.
//!
//! Layout: `FSDP`, version (1), kind (0 depth, 1 segmentation), mode (0 4:2:0,
//! 1 lossless), width (u16), height (u16), length of the compressed body (u32),
//! then the body: three planes as prediction residuals, deflated.
//!
//! * [`Mode::Lossless`]: the planes are G, R-G and B-G (differences modulo 256
//!   around 128). The reader gets exactly the bytes the writer had.
//! * [`Mode::Sub420`]: Y, Cb, Cr (BT.601 full range, integer arithmetic) with
//!   the chroma planes at half the size (each the mean of a 2x2 block, rebuilt
//!   by bilinear interpolation). Smaller, but not lossless. A grey picture is
//!   exact in both modes.

use miniz_oxide::deflate::compress_to_vec;
use miniz_oxide::inflate::decompress_to_vec_with_limit;

use crate::planes::{residuals, restore};
use crate::{CodecError, LEVEL, four, length, short, size_at};

const MAGIC: &[u8; 4] = b"FSDP";
const VERSION: u8 = 1;
const HEAD: usize = 4 + 1 + 1 + 1 + 2 + 2 + 4;
/// Longest side a picture may have.
pub const MAX_SIDE: usize = 4096;

/// Which network a picture is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// The depth network.
    Depth,
    /// The segmentation network.
    Seg,
}

impl Kind {
    fn byte(self) -> u8 {
        match self {
            Self::Depth => 0,
            Self::Seg => 1,
        }
    }

    /// The network's name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Depth => "depth",
            Self::Seg => "segmentation",
        }
    }
}

/// How the colour is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Half-size chroma.
    Sub420,
    /// Every byte kept.
    Lossless,
}

impl Mode {
    fn byte(self) -> u8 {
        match self {
            Self::Sub420 => 0,
            Self::Lossless => 1,
        }
    }
}

/// A decoded picture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Picture {
    /// Which network it is for.
    pub kind: Kind,
    /// Pixels in a row.
    pub w: usize,
    /// Rows.
    pub h: usize,
    /// `w * h * 3` interleaved bytes.
    pub rgb: Vec<u8>,
}

fn chroma_size(w: usize, h: usize) -> (usize, usize) {
    (w.div_ceil(2), h.div_ceil(2))
}

fn byte(value: i32) -> u8 {
    u8::try_from(value.clamp(0, 255)).unwrap_or(0)
}

/// RGB to Y, Cb, Cr of one pixel, BT.601 full range.
fn to_ycc(rgb: [u8; 3]) -> [u8; 3] {
    let [red, green, blue] = rgb.map(i32::from);
    [
        byte((19595 * red + 38470 * green + 7471 * blue + 32768) >> 16),
        byte((-11059 * red - 21709 * green + 32768 * blue + 8_421_376) >> 16),
        byte((32768 * red - 27439 * green - 5329 * blue + 8_421_376) >> 16),
    ]
}

fn to_rgb(luma: i32, blue: i32, red: i32) -> [u8; 3] {
    let (cb, cr) = (blue - 128, red - 128);
    [
        byte(luma + ((91881 * cr + 32768) >> 16)),
        byte(luma - ((22554 * cb + 46802 * cr + 32768) >> 16)),
        byte(luma + ((116_130 * cb + 32768) >> 16)),
    ]
}

/// Interleaved RGB to the planes Y (`w` x `h`), Cb and Cr (half size).
fn split(w: usize, h: usize, rgb: &[u8]) -> [Vec<u8>; 3] {
    let (cw, ch) = chroma_size(w, h);
    let mut luma = vec![0_u8; w * h];
    let mut sums = vec![[0_u32; 2]; cw * ch];
    let mut counts = vec![0_u32; cw * ch];
    for (i, pixel) in rgb.as_chunks::<3>().0.iter().enumerate() {
        let [y, cb, cr] = to_ycc(*pixel);
        luma[i] = y;
        let at = (i / w / 2) * cw + (i % w) / 2;
        sums[at][0] += u32::from(cb);
        sums[at][1] += u32::from(cr);
        counts[at] += 1;
    }
    let mean = |part: usize| {
        sums.iter()
            .zip(&counts)
            .map(|(sum, &n)| u8::try_from((sum[part] + n / 2) / n).unwrap_or(u8::MAX))
            .collect()
    };
    [luma, mean(0), mean(1)]
}

/// The two chroma samples for pixel `p` along an axis of `n` samples, which sit
/// between pixel pairs: the nearer one (weight 3 of 4) and the next one.
fn tap(p: usize, n: usize) -> (usize, usize) {
    let near = p / 2;
    let other = if p.is_multiple_of(2) {
        near.saturating_sub(1)
    } else {
        (near + 1).min(n - 1)
    };
    (near, other)
}

/// Planes to interleaved RGB.
fn join(w: usize, h: usize, planes: &[Vec<u8>; 3]) -> Vec<u8> {
    let (cw, ch) = chroma_size(w, h);
    let mut out = vec![0_u8; w * h * 3];
    for py in 0..h {
        let (y0, y1) = tap(py, ch);
        for px in 0..w {
            let (x0, x1) = tap(px, cw);
            let mix = |plane: &[u8]| {
                let at = |y: usize, x: usize| i32::from(plane[y * cw + x]);
                // Weights 3/4 and 1/4 on each axis: 9, 3, 3, 1 of 16.
                (9 * at(y0, x0) + 3 * at(y0, x1) + 3 * at(y1, x0) + at(y1, x1) + 8) >> 4
            };
            let pixel = to_rgb(
                i32::from(planes[0][py * w + px]),
                mix(&planes[1]),
                mix(&planes[2]),
            );
            out[(py * w + px) * 3..(py * w + px) * 3 + 3].copy_from_slice(&pixel);
        }
    }
    out
}

fn fits(w: usize, h: usize) -> bool {
    w != 0 && h != 0 && w <= MAX_SIDE && h <= MAX_SIDE
}

/// One picture as bytes. `rgb` is `w * h * 3` interleaved bytes.
///
/// # Errors
///
/// A size or buffer the format does not take.
pub fn encode(
    kind: Kind,
    mode: Mode,
    w: usize,
    h: usize,
    rgb: &[u8],
) -> Result<Vec<u8>, CodecError> {
    if !fits(w, h) {
        return Err(CodecError::new(format!(
            "a picture of {w} x {h} pixels does not fit the format"
        )));
    }
    if rgb.len() != w * h * 3 {
        return Err(CodecError::new(format!(
            "{} bytes for {w} x {h} RGB pixels ({} expected)",
            rgb.len(),
            w * h * 3
        )));
    }
    let mut res = Vec::new();
    match mode {
        Mode::Sub420 => {
            let [luma, cb, cr] = split(w, h, rgb);
            let (cw, ch) = chroma_size(w, h);
            res.reserve(w * h + 2 * cw * ch);
            residuals(w, h, &luma, &mut res);
            residuals(cw, ch, &cb, &mut res);
            residuals(cw, ch, &cr, &mut res);
        }
        Mode::Lossless => {
            let n = w * h;
            let mut green = vec![0_u8; n];
            let mut red = vec![0_u8; n];
            let mut blue = vec![0_u8; n];
            for (i, p) in rgb.as_chunks::<3>().0.iter().enumerate() {
                green[i] = p[1];
                red[i] = p[0].wrapping_sub(p[1]).wrapping_add(128);
                blue[i] = p[2].wrapping_sub(p[1]).wrapping_add(128);
            }
            res.reserve(3 * n);
            residuals(w, h, &green, &mut res);
            residuals(w, h, &red, &mut res);
            residuals(w, h, &blue, &mut res);
        }
    }
    let body = compress_to_vec(&res, LEVEL);
    let mut out = Vec::with_capacity(HEAD + body.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&[VERSION, kind.byte(), mode.byte()]);
    out.extend_from_slice(&short(w)?);
    out.extend_from_slice(&short(h)?);
    out.extend_from_slice(&length(body.len())?);
    out.extend_from_slice(&body);
    Ok(out)
}

/// The first picture of `b` and how many bytes it took.
///
/// # Errors
///
/// Bytes that are not a whole, sound picture.
pub fn decode_one(b: &[u8]) -> Result<(Picture, usize), CodecError> {
    if b.len() < HEAD || &b[..4] != MAGIC {
        return Err(CodecError::new(
            "this is not an FSDP picture (it does not start with FSDP)",
        ));
    }
    if b[4] != VERSION {
        return Err(CodecError::new(format!(
            "the picture is in format {}, this server reads format {VERSION}",
            b[4]
        )));
    }
    let kind = match b[5] {
        0 => Kind::Depth,
        1 => Kind::Seg,
        k => {
            return Err(CodecError::new(format!(
                "unknown picture kind {k} (0 depth, 1 segmentation)"
            )));
        }
    };
    let mode = match b[6] {
        0 => Mode::Sub420,
        1 => Mode::Lossless,
        m => {
            return Err(CodecError::new(format!(
                "unknown picture mode {m} (0 = 4:2:0, 1 = lossless)"
            )));
        }
    };
    let (w, h) = (size_at(b, 7), size_at(b, 9));
    let n = usize::try_from(u32::from_le_bytes(four(b, 11))).unwrap_or(usize::MAX);
    if !fits(w, h) {
        return Err(CodecError::new(format!(
            "a picture of {w} x {h} pixels is not accepted"
        )));
    }
    if b.len() - HEAD < n {
        return Err(CodecError::new(format!(
            "the picture is cut off: its header says {n} bytes of data, {} arrived",
            b.len() - HEAD
        )));
    }
    let (cw, ch) = chroma_size(w, h);
    let want = match mode {
        Mode::Sub420 => w * h + 2 * cw * ch,
        Mode::Lossless => 3 * w * h,
    };
    let res = decompress_to_vec_with_limit(&b[HEAD..HEAD + n], want)
        .map_err(|e| CodecError::new(format!("the picture's data is damaged: {:?}", e.status)))?;
    if res.len() != want {
        return Err(CodecError::new(format!(
            "the picture's data has {} bytes, {want} are needed for {w} x {h}",
            res.len()
        )));
    }
    let rgb = match mode {
        Mode::Sub420 => {
            let luma = restore(w, h, &res[..w * h]);
            let cb = restore(cw, ch, &res[w * h..w * h + cw * ch]);
            let cr = restore(cw, ch, &res[w * h + cw * ch..]);
            join(w, h, &[luma, cb, cr])
        }
        Mode::Lossless => {
            let n = w * h;
            let green = restore(w, h, &res[..n]);
            let red = restore(w, h, &res[n..2 * n]);
            let blue = restore(w, h, &res[2 * n..]);
            let mut rgb = vec![0_u8; 3 * n];
            for (i, p) in rgb.chunks_exact_mut(3).enumerate() {
                p[0] = red[i].wrapping_sub(128).wrapping_add(green[i]);
                p[1] = green[i];
                p[2] = blue[i].wrapping_sub(128).wrapping_add(green[i]);
            }
            rgb
        }
    };
    Ok((Picture { kind, w, h, rgb }, HEAD + n))
}

/// Every picture of a request body, in order, at most `max` of them: a few
/// bytes can stand for a large picture, so say how many the request may hold.
///
/// # Errors
///
/// An empty body, more than `max` pictures, or bytes that are not pictures.
pub fn decode_all(mut b: &[u8], max: usize) -> Result<Vec<Picture>, CodecError> {
    let mut pictures = Vec::new();
    while !b.is_empty() {
        if pictures.len() >= max {
            return Err(CodecError::new(format!(
                "the body holds more than {max} pictures"
            )));
        }
        let (picture, used) = decode_one(b)
            .map_err(|e| CodecError::new(format!("picture {}: {e}", pictures.len() + 1)))?;
        pictures.push(picture);
        b = &b[used..];
    }
    if pictures.is_empty() {
        return Err(CodecError::new("the body holds no picture"));
    }
    Ok(pictures)
}
