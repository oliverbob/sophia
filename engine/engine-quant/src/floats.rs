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

/// f32 -> IEEE 754 binary16, round-to-nearest-even. Used to store weights as
/// f16 (half the bytes of f32) for quantization-resident inference; decode with
/// `f16_to_f32`. Handles inf/nan, overflow to inf, subnormals, and underflow.
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xFF) as i32;
    let m = b & 0x007F_FFFF;

    if (b >> 23) & 0xFF == 0xFF {
        // Inf or NaN: preserve sign, set f16 inf, mark NaN by a mantissa bit.
        return sign | 0x7C00 | (((m != 0) as u16) << 9);
    }

    // f16 exponent field = f32 exponent - 127 + 15.
    let e16 = e - 112;

    if e16 >= 0x1F {
        return sign | 0x7C00; // overflow -> inf
    }
    if e16 >= 1 {
        // Normal f16: round the 23-bit mantissa to 10 bits (RNE). A round-up
        // that carries into bit 10 promotes the exponent (or inf at the top).
        let mut hi = m >> 13;
        let rem = m & 0x1FFF;
        if rem > 0x1000 || (rem == 0x1000 && (hi & 1) == 1) {
            hi += 1;
        }
        if hi == 0x400 {
            let e = e16 + 1;
            return if e >= 0x1F {
                sign | 0x7C00
            } else {
                sign | ((e as u16) << 10)
            };
        }
        return sign | ((e16 as u16) << 10) | hi as u16;
    }
    if e16 < -9 {
        return sign; // underflow to zero (below the smallest subnormal)
    }
    // Subnormal f16: shift the implicit-1 significand right so its leading bit
    // sits at 2^-24, then round to 10 bits. A carry into bit 10 naturally
    // becomes the smallest normal (exponent field 1), which is correct.
    let full = m | 0x0080_0000;
    let shift = 14 - e16;
    let mut mant = full >> shift;
    if rem_gt_half(full, shift) || (rem_eq_half(full, shift) && (mant & 1) == 1) {
        mant += 1;
    }
    sign | mant as u16
}

#[inline]
fn rem_gt_half(v: u32, shift: i32) -> bool {
    v & ((1u32 << shift) - 1) > (1u32 << (shift - 1))
}

#[inline]
fn rem_eq_half(v: u32, shift: i32) -> bool {
    v & ((1u32 << shift) - 1) == (1u32 << (shift - 1))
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
    fn f32_to_f16_exact() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(-1.0), 0xBC00);
        assert_eq!(f32_to_f16(2.0), 0x4000);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        assert_eq!(f32_to_f16(1.5), 0x3E00);
        assert_eq!(f32_to_f16(256.0), 0x5C00);
        assert!(f32_to_f16(f32::INFINITY) == 0x7C00);
        assert!(f32_to_f16(f32::NEG_INFINITY) == 0xFC00);
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn f32_to_f16_overflow_underflow() {
        // Beyond f16 max (65504) -> inf.
        assert!(f32_to_f16(70000.0) == 0x7C00);
        assert!(f32_to_f16(-70000.0) == 0xFC00);
        // f16 max is exactly representable.
        assert!(f32_to_f16(65504.0) == 0x7BFF);
        // Below the smallest subnormal (2^-25) -> signed zero.
        assert!(f32_to_f16(2f32.powi(-25)) == 0x0000);
        assert!(f32_to_f16(-2f32.powi(-25)) == 0x8000);
        // Smallest subnormal 2^-24 is representable.
        assert!(f32_to_f16(2f32.powi(-24)) == 0x0001);
    }

    #[test]
    fn f32_to_f16_rounds_to_nearest_even() {
        // 1 + 2^-11 is exactly halfway between 1.0 and 1+2^-10; RNE picks the
        // even mantissa (1.0, mantissa 0).
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11)), 0x3C00);
        // 1 + 3*2^-11 is the midpoint between 1+2^-10 (mantissa 1, odd) and
        // 1+2*2^-10 (mantissa 2, even); RNE picks the even one.
        assert_eq!(f32_to_f16(1.0 + 3.0 * 2f32.powi(-11)), 0x3C02);
        // Clearly above the midpoint -> rounds up.
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11) + 2f32.powi(-13)), 0x3C01);
        // 1 + 2^-10 is exact.
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-10)), 0x3C01);
    }

    #[test]
    fn f32_f16_round_trip() {
        // Every non-NaN f16 value round-trips exactly through f32. (NaN
        // payloads are not preserved bit-for-bit by design.)
        for bits in 0u32..0x10000 {
            let is_nan = (bits & 0x7C00) == 0x7C00 && (bits & 0x03FF) != 0;
            if is_nan {
                continue;
            }
            let x = f16_to_f32(bits as u16);
            assert_eq!(f32_to_f16(x), bits as u16, "bits {bits:#06x} -> {x}");
        }
    }

    #[test]
    fn e8m0_monotonic() {
        assert!(e8m0_to_f32(128) > e8m0_to_f32(127));
        assert!(e8m0_to_f32(127) > 0.0);
        assert_eq!(e8m0_to_f32(128), 1.0); // (128-1)<<23 == 127<<23 -> 2^0
    }
}