//! Per-format block dequantization + dispatcher.
//!
//! Each quantized format stores weights in fixed-size blocks; these decode
//! a block to f32. Layouts and decode math follow the public GGUF/ggml
//! quant schemes (cross-checked against the reference engine's block
//! structs), implemented originally in safe Rust.

use crate::codebook::{k4_scale_min, mxfp4_value, IQ4NL};
use crate::floats::{bf16_to_f32, e8m0_to_f32, f16_to_f32};
use crate::QuantError;

type Result<T> = std::result::Result<T, QuantError>;

#[inline]
fn u16le(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

#[inline]
fn u32le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// Decode 8 nibble-mapped values starting at `rem` within a 16-byte group.
/// `rem` in {0,8,16,24}: <16 -> low nibbles, >=16 -> high nibbles.
#[inline]
fn decode8_nibble_half<F>(qs: &[u8], rem: usize, scale: f32, map: F, out: &mut [f32])
where
    F: Fn(u8) -> f32,
{
    let hi = rem >= 16;
    let base = if hi { rem - 16 } else { rem };
    for i in 0..8 {
        let b = qs[base + i];
        let nib = if hi { b >> 4 } else { b & 0x0F };
        out[i] = map(nib) * scale;
    }
}

fn require(data: &[u8], numel: usize, block_k: usize, block_bytes: usize) -> Result<usize> {
    if !numel.is_multiple_of(block_k) {
        return Err(QuantError::BadLength);
    }
    let nblk = numel / block_k;
    if data.len() < nblk * block_bytes {
        return Err(QuantError::BadLength);
    }
    Ok(nblk)
}

// ---------------------------------------------------------------- float

/// Little-endian f32 passthrough (allocating).
pub fn dequant_f32(data: &[u8], numel: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; numel];
    dequant_f32_into(data, &mut out)?;
    Ok(out)
}

/// Little-endian f32 passthrough into a caller buffer.
pub fn dequant_f32_into(data: &[u8], out: &mut [f32]) -> Result<()> {
    if data.len() < out.len() * 4 {
        return Err(QuantError::BadLength);
    }
    let (chunks, _) = data.as_chunks::<4>();
    for (slot, chunk) in out.iter_mut().zip(chunks) {
        *slot = f32::from_le_bytes(*chunk);
    }
    Ok(())
}

/// IEEE half -> f32 (allocating).
pub fn dequant_f16(data: &[u8], numel: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; numel];
    dequant_f16_into(data, &mut out)?;
    Ok(out)
}

/// IEEE half -> f32 into a caller buffer.
pub fn dequant_f16_into(data: &[u8], out: &mut [f32]) -> Result<()> {
    if data.len() < out.len() * 2 {
        return Err(QuantError::BadLength);
    }
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = f16_to_f32(u16le(data, i * 2));
    }
    Ok(())
}

/// bfloat16 -> f32 (allocating).
pub fn dequant_bf16(data: &[u8], numel: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; numel];
    dequant_bf16_into(data, &mut out)?;
    Ok(out)
}

/// bfloat16 -> f32 into a caller buffer.
pub fn dequant_bf16_into(data: &[u8], out: &mut [f32]) -> Result<()> {
    if data.len() < out.len() * 2 {
        return Err(QuantError::BadLength);
    }
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = bf16_to_f32(u16le(data, i * 2));
    }
    Ok(())
}

// ---------------------------------------------------------------- 8-bit

/// Q8_0: 34-byte blocks — f16 scale `d`, then 32 signed bytes.
pub fn dequant_q8_0(data: &[u8], numel: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; numel];
    dequant_q8_0_into(data, &mut out)?;
    Ok(out)
}

/// Q8_0 decode into a caller buffer.
pub fn dequant_q8_0_into(data: &[u8], out: &mut [f32]) -> Result<()> {
    const BK: usize = 32;
    const BB: usize = 34;
    let numel = out.len();
    let nblk = require(data, numel, BK, BB)?;
    for blk in 0..nblk {
        let b = &data[blk * BB..blk * BB + BB];
        let d = f16_to_f32(u16le(b, 0));
        for j in 0..BK {
            out[blk * BK + j] = (b[2 + j] as i8) as f32 * d;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- 4/5-bit

/// Q4_0: 18-byte blocks — f16 scale, 16 packed-nibble bytes.
pub fn dequant_q4_0(data: &[u8], numel: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; numel];
    dequant_q4_0_into(data, &mut out)?;
    Ok(out)
}

/// Q4_0 decode into a caller buffer.
pub fn dequant_q4_0_into(data: &[u8], out: &mut [f32]) -> Result<()> {
    const BK: usize = 32;
    const BB: usize = 18;
    let numel = out.len();
    let nblk = require(data, numel, BK, BB)?;
    for blk in 0..nblk {
        let b = &data[blk * BB..blk * BB + BB];
        let d = f16_to_f32(u16le(b, 0));
        for j in 0..16 {
            let byte = b[2 + j];
            out[blk * BK + j] = ((byte & 0x0F) as i32 - 8) as f32 * d;
            out[blk * BK + 16 + j] = ((byte >> 4) as i32 - 8) as f32 * d;
        }
    }
    Ok(())
}

/// Q5_0: 22-byte blocks — f16 scale, 4-byte high-bit plane, 16 nibble bytes.
pub fn dequant_q5_0(data: &[u8], numel: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; numel];
    dequant_q5_0_into(data, &mut out)?;
    Ok(out)
}

/// Q5_0 decode into a caller buffer.
pub fn dequant_q5_0_into(data: &[u8], out: &mut [f32]) -> Result<()> {
    const BK: usize = 32;
    const BB: usize = 22;
    let numel = out.len();
    let nblk = require(data, numel, BK, BB)?;
    for blk in 0..nblk {
        let b = &data[blk * BB..blk * BB + BB];
        let d = f16_to_f32(u16le(b, 0));
        let qh = u32le(b, 2);
        for j in 0..16 {
            let xh0 = ((qh >> j) << 4) & 0x10;
            let xh1 = (qh >> (j + 12)) & 0x10;
            let lo = (b[6 + j] & 0x0F) as u32 | xh0;
            let hi = (b[6 + j] >> 4) as u32 | xh1;
            out[blk * BK + j] = (lo as i32 - 16) as f32 * d;
            out[blk * BK + 16 + j] = (hi as i32 - 16) as f32 * d;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- K-quants

/// Q4_K: 144-byte superblock — f16 d/dmin, 12 packed scale/min bytes,
/// 128 nibble bytes.
pub fn dequant_q4_k(data: &[u8], numel: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; numel];
    dequant_q4_k_into(data, &mut out)?;
    Ok(out)
}

/// Q4_K decode into a caller buffer.
pub fn dequant_q4_k_into(data: &[u8], out: &mut [f32]) -> Result<()> {
    const BK: usize = 256;
    const BB: usize = 144;
    let numel = out.len();
    let nblk = require(data, numel, BK, BB)?;
    for blk in 0..nblk {
        let b = &data[blk * BB..blk * BB + BB];
        let d = f16_to_f32(u16le(b, 0));
        let dmin = f16_to_f32(u16le(b, 2));
        for sub_k in (0..256).step_by(8) {
            let chunk64 = sub_k >> 6;
            let half32 = (sub_k >> 5) & 1;
            let off32 = sub_k & 31;
            let (sc, m) = k4_scale_min(chunk64 * 2 + half32, &b[4..16]);
            let ds = d * sc as f32;
            let ms = dmin * m as f32;
            let qbase = 16 + chunk64 * 32 + off32;
            for i in 0..8 {
                let byte = b[qbase + i];
                let nib = if half32 == 1 {
                    byte >> 4
                } else {
                    byte & 0x0F
                };
                out[blk * BK + sub_k + i] = ds * (nib as f32) - ms;
            }
        }
    }
    Ok(())
}

/// Q5_K: 176-byte superblock — Q4_K plus a 32-byte 5th-bit plane.
pub fn dequant_q5_k(data: &[u8], numel: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; numel];
    dequant_q5_k_into(data, &mut out)?;
    Ok(out)
}

/// Q5_K decode into a caller buffer.
pub fn dequant_q5_k_into(data: &[u8], out: &mut [f32]) -> Result<()> {
    const BK: usize = 256;
    const BB: usize = 176;
    let numel = out.len();
    let nblk = require(data, numel, BK, BB)?;
    for blk in 0..nblk {
        let b = &data[blk * BB..blk * BB + BB];
        let d = f16_to_f32(u16le(b, 0));
        let dmin = f16_to_f32(u16le(b, 2));
        for sub_k in (0..256).step_by(8) {
            let chunk64 = sub_k >> 6;
            let half32 = (sub_k >> 5) & 1;
            let off32 = sub_k & 31;
            let (sc, m) = k4_scale_min(chunk64 * 2 + half32, &b[4..16]);
            let ds = d * sc as f32;
            let ms = dmin * m as f32;
            let ubit = 1u8 << (chunk64 * 2 + half32);
            let ql_base = 48 + chunk64 * 32 + off32;
            let qh_base = 16 + off32;
            for i in 0..8 {
                let lo = if half32 == 1 {
                    b[ql_base + i] >> 4
                } else {
                    b[ql_base + i] & 0x0F
                };
                let hi = if b[qh_base + i] & ubit != 0 { 16 } else { 0 };
                out[blk * BK + sub_k + i] = ds * (lo + hi) as f32 - ms;
            }
        }
    }
    Ok(())
}

/// Q6_K: 210-byte superblock — 6-bit values (low nibble + 2-bit plane),
/// per-16 int8 scales, f16 d at the end.
pub fn dequant_q6_k(data: &[u8], numel: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; numel];
    dequant_q6_k_into(data, &mut out)?;
    Ok(out)
}

/// Q6_K decode into a caller buffer.
pub fn dequant_q6_k_into(data: &[u8], out: &mut [f32]) -> Result<()> {
    const BK: usize = 256;
    const BB: usize = 210;
    let numel = out.len();
    let nblk = require(data, numel, BK, BB)?;
    for blk in 0..nblk {
        let b = &data[blk * BB..blk * BB + BB];
        let d = f16_to_f32(u16le(b, 208));
        for sub_k in (0..256).step_by(8) {
            let half128 = sub_k >> 7;
            let quad32 = (sub_k >> 5) & 3;
            let l0 = sub_k & 31;
            let ql_off = half128 * 64 + (if quad32 & 1 != 0 { 32 } else { 0 }) + l0;
            let qh_off = 128 + half128 * 32 + l0;
            let sc_idx = half128 * 8 + (l0 >> 4) + 2 * quad32;
            let ds = d * (b[192 + sc_idx] as i8) as f32;
            let qh_shift = 2 * quad32;
            for i in 0..8 {
                let lb = b[ql_off + i];
                let low4 = if quad32 >= 2 { lb >> 4 } else { lb & 0x0F };
                let hi2 = (b[qh_off + i] >> qh_shift) & 3;
                let q = (low4 | (hi2 << 4)) as i32 - 32;
                out[blk * BK + sub_k + i] = ds * q as f32;
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- IQ4 / MX

/// IQ4_NL: 18-byte blocks — f16 scale + 16 codebook-indexed nibble bytes.
pub fn dequant_iq4_nl(data: &[u8], numel: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; numel];
    dequant_iq4_nl_into(data, &mut out)?;
    Ok(out)
}

/// IQ4_NL decode into a caller buffer.
pub fn dequant_iq4_nl_into(data: &[u8], out: &mut [f32]) -> Result<()> {
    const BK: usize = 32;
    const BB: usize = 18;
    let numel = out.len();
    let nblk = require(data, numel, BK, BB)?;
    for blk in 0..nblk {
        let b = &data[blk * BB..blk * BB + BB];
        let d = f16_to_f32(u16le(b, 0));
        for sub_k in (0..32).step_by(8) {
            decode8_nibble_half(
                &b[2..18],
                sub_k,
                d,
                |n| IQ4NL[n as usize] as f32,
                &mut out[blk * BK + sub_k..blk * BK + sub_k + 8],
            );
        }
    }
    Ok(())
}

/// IQ4_XS: 136-byte superblock — f16 d, 6 bytes of 6-bit per-32 sub-block
/// scales (4-bit low fields + 2-bit high fields), 128 codebook nibble bytes.
pub fn dequant_iq4_xs(data: &[u8], numel: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; numel];
    dequant_iq4_xs_into(data, &mut out)?;
    Ok(out)
}

/// IQ4_XS decode into a caller buffer.
pub fn dequant_iq4_xs_into(data: &[u8], out: &mut [f32]) -> Result<()> {
    const BK: usize = 256;
    const BB: usize = 136;
    let numel = out.len();
    let nblk = require(data, numel, BK, BB)?;
    for blk in 0..nblk {
        let b = &data[blk * BB..blk * BB + BB];
        let d = f16_to_f32(u16le(b, 0));
        let scales_h = u16le(b, 2);
        let scales_l = u32le(b, 4);
        for sub_k in (0..256).step_by(8) {
            let ib = sub_k >> 5;
            let rem = sub_k & 31;
            let lo = (scales_l >> (4 * ib)) & 0x0F;
            let hi = (((scales_h >> (2 * ib)) & 3) as u32) << 4;
            let ls = lo | hi;
            let dl = d * (ls as i32 - 32) as f32;
            decode8_nibble_half(
                &b[8 + ib * 16..8 + ib * 16 + 16],
                rem,
                dl,
                |n| IQ4NL[n as usize] as f32,
                &mut out[blk * BK + sub_k..blk * BK + sub_k + 8],
            );
        }
    }
    Ok(())
}

/// MXFP4: 17-byte blocks — e8m0 scale byte + 16 nibble bytes.
pub fn dequant_mxfp4(data: &[u8], numel: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; numel];
    dequant_mxfp4_into(data, &mut out)?;
    Ok(out)
}

/// MXFP4 decode into a caller buffer.
pub fn dequant_mxfp4_into(data: &[u8], out: &mut [f32]) -> Result<()> {
    const BK: usize = 32;
    const BB: usize = 17;
    let numel = out.len();
    let nblk = require(data, numel, BK, BB)?;
    for blk in 0..nblk {
        let b = &data[blk * BB..blk * BB + BB];
        let d = e8m0_to_f32(b[0]);
        for sub_k in (0..32).step_by(8) {
            decode8_nibble_half(
                &b[1..17],
                sub_k,
                d,
                |n| mxfp4_value(n) as f32,
                &mut out[blk * BK + sub_k..blk * BK + sub_k + 8],
            );
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- dispatcher

/// Dequantize a tensor. `type_id` is the GGUF ggml type id; `numel` is the
/// element count. Returns f32 weights in logical order.
pub fn dequant(type_id: u32, data: &[u8], numel: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; numel];
    dequant_into(type_id, data, &mut out)?;
    Ok(out)
}

/// Decode into a caller-provided buffer (zero extra allocation). The buffer
/// length is the element count; `type_id` is the GGUF ggml type id.
pub fn dequant_into(type_id: u32, data: &[u8], out: &mut [f32]) -> Result<()> {
    match type_id {
        0 => dequant_f32_into(data, out),
        1 => dequant_f16_into(data, out),
        30 => dequant_bf16_into(data, out),
        8 => dequant_q8_0_into(data, out),
        2 => dequant_q4_0_into(data, out),
        6 => dequant_q5_0_into(data, out),
        12 => dequant_q4_k_into(data, out),
        13 => dequant_q5_k_into(data, out),
        14 => dequant_q6_k_into(data, out),
        20 => dequant_iq4_nl_into(data, out),
        23 => dequant_iq4_xs_into(data, out),
        39 => dequant_mxfp4_into(data, out),
        other => Err(QuantError::UnsupportedType(other)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_passthrough() {
        let data = [1.0f32, -2.5, 3.5].iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
        let out = dequant(0, &data, 3).unwrap();
        assert_eq!(out, vec![1.0, -2.5, 3.5]);
    }

    #[test]
    fn q8_0_decodes() {
        // d = 1.0 (f16 0x3C00), qs = [1, -1, 2, -2, ...]
        let mut data = vec![0x00, 0x3C]; // d = 1.0
        for v in [1i8, -1, 2, -2, 3, -4, 5, 8] {
            data.push(v as u8);
        }
        data.extend(std::iter::repeat_n(0, 24)); // pad to 32
        let out = dequant(8, &data, 32).unwrap();
        assert_eq!(out[0], 1.0);
        assert_eq!(out[1], -1.0);
        assert_eq!(out[2], 2.0);
        assert_eq!(out[3], -2.0);
    }

    #[test]
    fn unsupported_type_errors() {
        assert!(dequant(999, &[], 0).is_err());
    }

    #[test]
    fn bad_length_errors() {
        assert!(dequant(8, &[0; 4], 32).is_err()); // not enough for a block
    }

    // -- hand-built blocks: distinct per-subblock scales catch any error in
    //    nibble extraction, subblock indexing, or scale packing.

    const F16_ONE: u16 = 0x3C00;

    fn k_scales_sc_plus_1() -> [u8; 12] {
        // Encodes sc[j] = j+1, m[j] = 0 for j in 0..8 under k4_scale_min.
        [1, 2, 3, 4, 0, 0, 0, 0, 5, 6, 7, 8]
    }

    #[test]
    fn q4_0_known_nibbles() {
        let mut data = vec![0u8; 18];
        data[0..2].copy_from_slice(&F16_ONE.to_le_bytes());
        data[2] = 0x23; // lo=3, hi=2
        data[3] = 0x00;
        for b in data[4..].iter_mut() {
            *b = 0xFF; // lo=hi=15 -> 7
        }
        let out = dequant(2, &data, 32).unwrap();
        assert_eq!(out[0], 3.0 - 8.0);
        assert_eq!(out[1], 0.0 - 8.0);
        assert_eq!(out[16], 2.0 - 8.0);
        assert_eq!(out[17], 0.0 - 8.0);
        assert_eq!(out[2], 7.0);
        assert_eq!(out[18], 7.0);
    }

    #[test]
    fn q5_0_high_bit_from_qh() {
        let mut data = vec![0u8; 22];
        data[0..2].copy_from_slice(&F16_ONE.to_le_bytes());
        data[2..6].copy_from_slice(&(0x0001_0001u32).to_le_bytes()); // bit0 and bit16
        data[6] = 0x05;
        let out = dequant(6, &data, 32).unwrap();
        assert_eq!(out[0], 5.0 + 16.0 - 16.0); // lo=5, high bit set
        assert_eq!(out[16], 0.0 + 16.0 - 16.0); // lo=0, high bit set (bit16)
        assert_eq!(out[1], -16.0); // lo=0, no high bit
        assert_eq!(out[17], -16.0);
    }

    #[test]
    fn q4_k_distinct_scales() {
        let mut data = Vec::with_capacity(144);
        data.extend_from_slice(&F16_ONE.to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes()); // dmin = 0
        data.extend_from_slice(&k_scales_sc_plus_1());
        data.extend(std::iter::repeat_n(0x11u8, 128)); // every nibble = 1
        let out = dequant(12, &data, 256).unwrap();
        // Subblock j covers 32 weights; scale j+1, min 0 -> out = j+1.
        for (j, chunk) in out.chunks(32).enumerate() {
            assert!(chunk.iter().all(|&v| v == (j + 1) as f32), "q4_k chunk {j}");
        }
    }

    #[test]
    fn q5_k_high_bit_via_qh() {
        let mut data = Vec::with_capacity(176);
        data.extend_from_slice(&F16_ONE.to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes()); // dmin = 0
        data.extend_from_slice(&k_scales_sc_plus_1());
        data.extend(std::iter::repeat_n(0u8, 32)); // qh: only byte 0 set below
        data[16] = 0x01; // qh[0] bit0 -> high bit for subblock 0
        data.extend(std::iter::repeat_n(0x11u8, 128)); // ql: lo=hi=1
        let out = dequant(13, &data, 256).unwrap();
        assert_eq!(out[0], 17.0); // subblock 0, high bit adds 16
        assert_eq!(out[8], 1.0); // same subblock, qh[8] unset
        for (j, chunk) in out.chunks(32).enumerate().skip(1) {
            assert!(chunk.iter().all(|&v| v == (j + 1) as f32), "q5_k chunk {j}");
        }
    }

    #[test]
    fn q6_k_scales_and_sign() {
        let mut data = vec![0u8; 210];
        // ql[0..16] = 0x02 (lo nibble 2), ql[32..48] = 0x01 (lo nibble 1)
        data[..16].fill(0x02);
        data[32..48].fill(0x01);
        // qh[0..16] = 0x04 (only used by quad32=1 via >>2)
        data[128..144].fill(0x04);
        // scales: scales[0]=1, scales[2]=-2
        data[192] = 1;
        data[194] = (-2i8) as u8;
        data[208..210].copy_from_slice(&F16_ONE.to_le_bytes());
        let out = dequant(14, &data, 256).unwrap();
        // sub_k 0..15: quad32=0, low4=2, hi2=(4>>0)&3=0 -> q=2-32=-30, sc=1
        assert!(out[..16].iter().all(|&v| v == -30.0), "q6_k 0..16");
        // sub_k 16..31: ql=0 -> q=-32, but scales[1]=0 -> 0
        assert!(out[16..32].iter().all(|&v| v == 0.0));
        // sub_k 32..47: quad32=1, low4=1, hi2=(4>>2)&3=1 -> q=17-32=-15, sc=-2
        assert!(out[32..48].iter().all(|&v| v == 30.0), "q6_k 32..48");
        // sub_k 48..: ql=0 -> q=-32, scales 0 -> 0
        assert!(out[48..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn iq4_nl_codebook_scaled() {
        let mut data = vec![0u8; 18];
        data[0..2].copy_from_slice(&F16_ONE.to_le_bytes());
        data[2..10].fill(0x02); // lo nibble 2 -> -83
        data[10..18].fill(0x01); // lo nibble 1 -> -104
        let out = dequant(20, &data, 32).unwrap();
        assert!(out[..8].iter().all(|&v| v == -83.0));
        assert!(out[8..16].iter().all(|&v| v == -104.0));
        assert!(out[16..].iter().all(|&v| v == -127.0)); // hi nibbles 0 -> codebook[0]
    }

    #[test]
    fn iq4_xs_split_scale_fields() {
        let mut data = vec![0u8; 136];
        data[0..2].copy_from_slice(&F16_ONE.to_le_bytes()); // d = 1.0
        // ls = lo4 | (hi2 << 4); want ls = 33 -> dl = +1 for ib0, ls = 32 ->
        // dl = 0 for ib1..7: hi2 = 2 for all eight ibs -> scales_h = 0xAAAA,
        // lo4 = 1 only for ib0.
        data[2..4].copy_from_slice(&0b1010_1010_1010_1010u16.to_le_bytes()); // hi2=2 for all 8 ibs
        data[4..8].copy_from_slice(&0x0000_0001u32.to_le_bytes()); // scales_l: ib0 lo4=1
        data[8..24].fill(0x01); // lo nibble 1 -> -104, hi nibble 0 -> -127
        let out = dequant(23, &data, 256).unwrap();
        // ib0, rem<16: lo nibbles -> codebook[1] * 1
        assert!(out[..16].iter().all(|&v| v == -104.0), "iq4_xs 0..16");
        // ib0, rem>=16: hi nibbles -> codebook[0] * 1
        assert!(out[16..32].iter().all(|&v| v == -127.0));
        // ib>=1: ls = 32 -> dl = 0 -> everything zero
        assert!(out[32..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn mxfp4_e8m0_scale() {
        let mut data = vec![0u8; 17];
        data[0] = 127; // d = (127-1)<<23 -> 2^-1 = 0.5
        data[1] = 0x10; // lo=0, hi=1 -> out[0]=0, out[16]=0.5
        data[2] = 0x09; // lo=9 -> -1*0.5, hi=0 -> 0
        let out = dequant(39, &data, 32).unwrap();
        assert_eq!(out[0], 0.0);
        assert_eq!(out[16], 0.5);
        assert_eq!(out[1], -0.5);
        assert_eq!(out[17], 0.0);
    }

    #[test]
    fn f16_bf16_roundtrip() {
        let data: Vec<u8> = [0x3C00u16, 0xC000, 0x3800]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let out = dequant(1, &data, 3).unwrap();
        assert_eq!(out, vec![1.0, -2.0, 0.5]);

        let bf: Vec<u8> = [0x3F80u16, 0xC000, 0x4060]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let out = dequant(30, &bf, 3).unwrap();
        assert_eq!(out, vec![1.0, -2.0, 3.5]);
    }
}