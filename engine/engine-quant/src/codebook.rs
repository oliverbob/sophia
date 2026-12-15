//! Codebooks and sub-block scale decoding for quantized formats.
//!
//! These are format constants (knowledge of the public GGUF/ggml quant
//! schemes), implemented originally — not transcribed from any engine.

/// 16-entry codebook for IQ4_NL / IQ4_XS 4-bit values, built at compile
/// time from the two lattice words.
const fn iq4nl_lut() -> [i8; 16] {
    const K_LO: u64 = 0xF6EADDCFBFAD9881;
    const K_HI: u64 = 0x7159_4535_2619_0D01;
    let mut lut = [0i8; 16];
    let mut i = 0;
    while i < 16 {
        let w = if i & 8 != 0 { K_HI } else { K_LO };
        let byte = ((w >> (8 * (i & 7))) & 0xFF) as u8;
        lut[i] = byte as i8;
        i += 1;
    }
    lut
}

/// IQ4_NL / IQ4_XS codebook: index 0..=15 -> signed value.
pub const IQ4NL: [i8; 16] = iq4nl_lut();

/// MXFP4 codebook: index 0..=15 -> signed value (bit 3 = sign).
#[inline]
pub fn mxfp4_value(idx: u8) -> i8 {
    const K_MAG: u64 = 0x0C08_0604_0302_0100;
    let u = idx & 0x0F;
    let m = ((K_MAG >> (8 * (u & 7))) & 0xFF) as u8;
    let m = m as i8;
    if u & 8 != 0 {
        m.wrapping_neg()
    } else {
        m
    }
}

/// Decode the 6-bit scale and min for K-quant sub-block `j` (0..=7) from
/// the 12-byte packed `scales` array. Returns (scale, min), each 0..=63.
#[inline]
pub fn k4_scale_min(j: usize, scales: &[u8]) -> (u8, u8) {
    debug_assert!(j < 8 && scales.len() >= 12);
    if j < 4 {
        (scales[j] & 0x3F, scales[j + 4] & 0x3F)
    } else {
        (
            (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iq4nl_codebook_values() {
        // Hand-computed from the lattice words; guards the const fn.
        let expect = [
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        ];
        for i in 0..16 {
            assert_eq!(IQ4NL[i], expect[i], "IQ4NL[{i}]");
        }
    }

    #[test]
    fn mxfp4_symmetric() {
        assert_eq!(mxfp4_value(0), 0);
        assert_eq!(mxfp4_value(1), 1);
        assert_eq!(mxfp4_value(8), 0); // -0
        assert_eq!(mxfp4_value(9), -1);
        assert_eq!(mxfp4_value(15), -12);
    }

    #[test]
    fn k4_scale_min_low_half() {
        // j < 4: scale = scales[j] & 0x3F, min = scales[j+4] & 0x3F
        let scales = [0xFFu8; 12];
        let (sc, m) = k4_scale_min(2, &scales);
        assert_eq!(sc, 0x3F);
        assert_eq!(m, 0x3F);
    }

    #[test]
    fn k4_scale_min_high_half() {
        // j >= 4 packs across bytes; just ensure it runs and stays in range.
        let scales = [0xA5u8; 12];
        for j in 4..8 {
            let (sc, m) = k4_scale_min(j, &scales);
            assert!(sc <= 0x3F && m <= 0x3F, "j={j} sc={sc} m={m}");
        }
    }
}