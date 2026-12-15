//! Floating-point format conversions (original implementation).
//!
//! GGUF tensors carry weights in several float encodings; these convert
//! them to f32 for compute. Pure, no-std-friendly, branch-light.

/// IEEE 754 binary16 -> f32.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x3FF) as u32;

    let magnitude = if exp == 0 {
        if mant == 0 {
            0
        } else {
            // Subnormal half: value = mant * 2^-24. Normalize so the leading
            // 1 sits at f32 mantissa bit 23.
            let pos = 31 - mant.leading_zeros(); // highest set bit, 0..=9
            let e = pos + 103; // biased f32 exponent (127 + (pos - 24))
            let m = (mant - (1 << pos)) << (23 - pos);
            (e << 23) | m
        }
    } else if exp == 0x1F {
        // Inf or NaN.
        0x7F80_0000 | (mant << 13)
    } else {
        // Normal: rebias exponent 15 -> 127 (add 112), shift mantissa.
        ((exp + 112) << 23) | (mant << 13)
    };

    f32::from_bits((((bits >> 15) & 1) as u32) << 31 | magnitude)
}

/// Bfloat16 -> f32 (bf16 is the top 16 bits of an f32).
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// E8M0 scale byte -> f32 (MXFP4 block scale). Mirrors the reference
/// encoding exactly (sub-2 exponents map to tiny powers of two).
#[inline]
pub fn e8m0_to_f32(bits: u8) -> f32 {
    let f32_bits = if bits < 2 {
        0x0020_0000u32 << bits
    } else {
        ((bits as u32) - 1) << 23
    };
    f32::from_bits(f32_bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_special_and_powers() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x8000), -0.0);
        assert_eq!(f16_to_f32(0x3C00), 1.0); // exp=15, mant=0
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert_eq!(f16_to_f32(0x4000), 2.0); // exp=16, mant=0
        assert_eq!(f16_to_f32(0x5C00), 256.0); // exp=23 -> 2^(23-15)=256
        assert!(f16_to_f32(0x7C00).is_infinite());
        assert!(f16_to_f32(0xFC00).is_infinite() && f16_to_f32(0xFC00) < 0.0);
        assert!(f16_to_f32(0x7E00).is_nan());
    }

    #[test]
    fn f16_subnormal() {
        // smallest positive subnormal: 2^-24
        let v = f16_to_f32(0x0001);
        assert!((v - 2f32.powi(-24)).abs() < 1e-9, "got {v}");
        // largest subnormal: 1023 * 2^-24
        let v = f16_to_f32(0x03FF);
        assert!((v - 1023f32 * 2f32.powi(-24)).abs() < 1e-6, "got {v}");
    }

    #[test]
    fn f16_fractional() {
        // 1.5 = exp 15, mant 0x200 -> 0x3E00
        assert_eq!(f16_to_f32(0x3E00), 1.5);
        // -1.5
        assert_eq!(f16_to_f32(0xBE00), -1.5);
        // 0xBC00 is -1.0 (exp=15, mant=0)
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        // 0.5 = exp 14, mant 0 -> 0x3800
        assert_eq!(f16_to_f32(0x3800), 0.5);
    }

    #[test]
    fn bf16_conversions() {
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert_eq!(bf16_to_f32(0xC000), -2.0);
        assert_eq!(bf16_to_f32(0x0000), 0.0);
        let x: f32 = -13.375;
        let bits = (x.to_bits() >> 16) as u16;
        assert!((bf16_to_f32(bits) - x).abs() < 0.001);
    }

    #[test]
    fn e8m0_monotonic() {
        assert!(e8m0_to_f32(128) > e8m0_to_f32(127));
        assert!(e8m0_to_f32(127) > 0.0);
        assert_eq!(e8m0_to_f32(128), 1.0); // (128-1)<<23 == 127<<23 -> 2^0
    }
}