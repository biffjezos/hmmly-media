//! Black bars: columns and rows are taken as maxima of luminance over a clip; a
//! column or row that never gets brighter than the limit is part of a bar.

use crate::{ImageError, fits, size, zeroed};

const LIMIT: f32 = 24.0;

/// The brightest value of every column and row over the frames added.
#[derive(Debug, Clone)]
pub struct Bars {
    w: usize,
    h: usize,
    col: Vec<f32>,
    row: Vec<f32>,
}

impl Bars {
    /// For frames of `w` x `h` pixels.
    ///
    /// # Errors
    ///
    /// See [`ImageError`].
    pub fn new(w: usize, h: usize) -> Result<Self, ImageError> {
        size(w, h, 4)?;
        Ok(Self {
            w,
            h,
            col: zeroed(w)?,
            row: zeroed(h)?,
        })
    }

    /// One frame of RGBA bytes.
    ///
    /// # Errors
    ///
    /// [`ImageError::Length`]; the frame is then not counted.
    pub fn add(&mut self, rgba: &[u8]) -> Result<(), ImageError> {
        fits(rgba, self.w, self.h, 4)?;
        for y in 0..self.h {
            for x in 0..self.w {
                let p = &rgba[(y * self.w + x) * 4..];
                let l = 0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]);
                self.col[x] = self.col[x].max(l);
                self.row[y] = self.row[y].max(l);
            }
        }
        Ok(())
    }

    /// `(left, top, width, height)` of the picture area, in the pixels of the
    /// frames given. An axis of which a third or more would be cut is kept
    /// whole: a dark scene is not a bar.
    #[must_use]
    pub fn picture(&self) -> (usize, usize, usize, usize) {
        fn cut(v: &[f32]) -> (usize, usize) {
            let n = v.len();
            let a = v.iter().take_while(|m| **m < LIMIT).count();
            let b = v.iter().rev().take_while(|m| **m < LIMIT).count();
            if a + b < n / 3 { (a, b) } else { (0, 0) }
        }
        let (l, r) = cut(&self.col);
        let (t, b) = cut(&self.row);
        (l, t, self.w - l - r, self.h - t - b)
    }
}
