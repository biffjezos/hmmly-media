//! Conversions between integers and `f32` with the results of `as`, which the
//! lints do not allow.

use crate::ImageError;

/// `n` as the nearest `f32`; sides beyond `u32` are refused.
pub(crate) fn float(n: usize) -> Result<f32, ImageError> {
    let n = u32::try_from(n).map_err(|_| ImageError::TooLarge)?;
    let bytes = n.to_be_bytes();
    // Both halves are exact, so the sum is rounded once.
    let high = f32::from(u16::from_be_bytes([bytes[0], bytes[1]]));
    let low = f32::from(u16::from_be_bytes([bytes[2], bytes[3]]));
    Ok(high * 65_536.0 + low)
}

/// The whole part of `x`; zero below one and for what is not a number.
pub(crate) fn whole(x: f32) -> usize {
    if x.is_nan() || x < 1.0 {
        return 0;
    }
    let bits = x.to_bits();
    let exponent = ((bits >> 23) & 0xff) - 127;
    if exponent >= u64::BITS {
        return usize::MAX;
    }
    let mantissa = u64::from((bits & 0x007f_ffff) | 0x0080_0000);
    let value = if exponent <= 23 {
        mantissa >> (23 - exponent)
    } else {
        mantissa << (exponent - 23)
    };
    usize::try_from(value).unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_parts() {
        for (x, n) in [
            (-3.0, 0),
            (0.999, 0),
            (1.0, 1),
            (2.5, 2),
            (254.99998, 254),
            (255.0, 255),
            (16_777_215.0, 16_777_215),
            (33_554_432.0, 33_554_432),
        ] {
            assert_eq!(whole(x), n, "{x}");
        }
        assert_eq!(whole(f32::NAN), 0);
        assert_eq!(whole(f32::INFINITY), usize::MAX);
    }

    #[test]
    fn integers_round_to_the_nearest_float() {
        assert_eq!(float(0).unwrap().to_bits(), 0.0_f32.to_bits());
        assert_eq!(float(65_537).unwrap().to_bits(), 65_537.0_f32.to_bits());
        // Halfway between two floats goes to the even one.
        assert_eq!(
            float(16_777_217).unwrap().to_bits(),
            16_777_216.0_f32.to_bits()
        );
        assert_eq!(
            float(16_777_219).unwrap().to_bits(),
            16_777_220.0_f32.to_bits()
        );
    }
}
