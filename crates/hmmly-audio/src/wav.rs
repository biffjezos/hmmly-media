//! Writing [`Planar`] audio as a WAV file.

use std::io::{self, Write};

use crate::{MAX_SAMPLE_RATE, MIN_SAMPLE_RATE, Planar};

/// How samples are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleFormat {
    /// 16-bit integers; samples are clamped to -1 to 1.
    Pcm16,
    /// 32-bit floats, unchanged.
    Float32,
}

/// Write `audio` as a WAV file. The output is not buffered here, so give it a
/// buffered writer.
///
/// # Errors
///
/// [`io::ErrorKind::InvalidInput`] for a sample rate outside the crate's limits
/// or audio too large for a WAV file, otherwise the writer's errors.
pub fn write<W: Write>(
    mut out: W,
    audio: &Planar,
    sample_rate: u32,
    format: SampleFormat,
) -> io::Result<()> {
    let invalid = |what| io::Error::new(io::ErrorKind::InvalidInput, what);
    if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&sample_rate) {
        return Err(invalid("sample rate out of range"));
    }
    let (tag, width): (u16, u16) = match format {
        SampleFormat::Pcm16 => (1, 2),
        SampleFormat::Float32 => (3, 4),
    };
    let channels =
        u16::try_from(audio.channel_count()).map_err(|_| invalid("too many channels"))?;
    let align = channels * width;
    // Formats other than integer PCM carry an empty extension and a `fact`
    // chunk with the frame count.
    let float = format == SampleFormat::Float32;
    let header: u32 = if float { 50 } else { 36 };
    let data = u32::try_from(audio.frames())
        .ok()
        .and_then(|frames| frames.checked_mul(u32::from(align)))
        .filter(|data| data.checked_add(header).is_some())
        .ok_or_else(|| invalid("audio too large for a WAV file"))?;

    out.write_all(b"RIFF")?;
    out.write_all(&(header + data).to_le_bytes())?;
    out.write_all(b"WAVEfmt ")?;
    out.write_all(&(if float { 18_u32 } else { 16 }).to_le_bytes())?;
    out.write_all(&tag.to_le_bytes())?;
    out.write_all(&channels.to_le_bytes())?;
    out.write_all(&sample_rate.to_le_bytes())?;
    out.write_all(&(sample_rate * u32::from(align)).to_le_bytes())?;
    out.write_all(&align.to_le_bytes())?;
    out.write_all(&(width * 8).to_le_bytes())?;
    if float {
        out.write_all(&0_u16.to_le_bytes())?;
        out.write_all(b"fact")?;
        out.write_all(&4_u32.to_le_bytes())?;
        out.write_all(&(data / u32::from(align)).to_le_bytes())?;
    }
    out.write_all(b"data")?;
    out.write_all(&data.to_le_bytes())?;

    for frame in 0..audio.frames() {
        for channel in 0..audio.channel_count() {
            let sample = audio.channel(channel).map_or(0.0, |c| c[frame]);
            match format {
                SampleFormat::Pcm16 => out.write_all(&to_pcm16(sample).to_le_bytes())?,
                SampleFormat::Float32 => out.write_all(&sample.to_le_bytes())?,
            }
        }
    }
    out.flush()
}

/// Full scale is -32768 to 32767.
fn to_pcm16(sample: f32) -> i16 {
    let sample = sample.clamp(-1.0, 1.0);
    let scale = if sample < 0.0 { 32_768.0 } else { 32_767.0 };
    // Adding 2^23 puts a whole number of this size into the low mantissa bits,
    // which converts without a lossy cast.
    let shifted = (sample * scale).round() + 32_768.0 + 8_388_608.0;
    let offset = i32::try_from(shifted.to_bits() & 0x1_FFFF).unwrap_or(32_768);
    i16::try_from(offset - 32_768).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(format: SampleFormat) -> Vec<u8> {
        let audio =
            Planar::from_channels(vec![vec![0.0, -1.0, 2.0], vec![0.5, -2.0, 1.0]]).unwrap();
        let mut out = Vec::new();
        write(&mut out, &audio, 48_000, format).unwrap();
        out
    }

    fn u32_at(b: &[u8], i: usize) -> u32 {
        u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
    }

    #[test]
    fn pcm16_is_interleaved_and_clamped() {
        let out = bytes(SampleFormat::Pcm16);
        assert_eq!((&out[..4], &out[8..16]), (&b"RIFF"[..], &b"WAVEfmt "[..]));
        assert_eq!(u32_at(&out, 4) as usize, out.len() - 8);
        assert_eq!(u32_at(&out, 24), 48_000);
        assert_eq!(u32_at(&out, 40), 12);
        let samples: Vec<i16> = out[44..]
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(samples, [0, 16_384, i16::MIN, i16::MIN, i16::MAX, i16::MAX]);
    }

    #[test]
    fn float_keeps_samples_and_states_the_frames() {
        let out = bytes(SampleFormat::Float32);
        assert_eq!(u32_at(&out, 4) as usize, out.len() - 8);
        assert_eq!(u16::from_le_bytes([out[20], out[21]]), 3);
        assert_eq!((&out[38..42], u32_at(&out, 46)), (&b"fact"[..], 3));
        assert_eq!((&out[50..54], u32_at(&out, 54)), (&b"data"[..], 24));
        let samples: Vec<u32> = out[58..].chunks_exact(4).map(|c| u32_at(c, 0)).collect();
        let expected: [f32; 6] = [0.0, 0.5, -1.0, -2.0, 2.0, 1.0];
        assert_eq!(samples, expected.map(f32::to_bits));
    }

    #[test]
    fn every_pcm16_value_survives() {
        for value in i16::MIN..=i16::MAX {
            let scale = if value < 0 { 32_768.0 } else { 32_767.0 };
            assert_eq!(to_pcm16(f32::from(value) / scale), value);
        }
    }

    #[test]
    fn a_bad_rate_is_an_error() {
        let audio = Planar::from_channels(vec![vec![0.0]]).unwrap();
        let error = write(Vec::new(), &audio, 1, SampleFormat::Pcm16).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    }
}
