//! Bit-exactness validation for the IQ4_XS expert repack (path A, increment 1).
//!
//! The interleaved GGUF stores one IQ4_XS block per (hidden, inter) position,
//! covering all 256 experts. Path A repacks to expert-contiguous access while
//! keeping the original codes + per-position scales, so the values must be
//! bit-identical to the direct dequant. This reconstructs, for sampled
//! positions of every expert, the value from (block header, subwindow, nibble)
//! using the split-layout formula and compares bit-for-bit against
//! engine-quant's dequant of the interleaved tensor.

use std::path::PathBuf;

fn shard(i: usize) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-0000{i}-of-00002.gguf"
    ))
}

/// IQ4_XS non-linear lattice (matches engine-quant / dequant.cuh).
const LUT: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Split-layout dequant: value for expert `e` from one 136-byte IQ4_XS block.
fn iq4xs_value(block: &[u8], e: usize) -> f32 {
    let d = engine_quant::floats::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let scales_h = u16::from_le_bytes([block[2], block[3]]) as u32;
    let scales_l =
        u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let w = (e / 32) as u32;
    let lo = (scales_l >> (4 * w)) & 0xF;
    let hi = ((scales_h >> (2 * w)) & 3) << 4;
    let dl = d * ((((lo | hi) as i32) - 32) as f32);
    let k = e % 32;
    let qs = &block[8 + (w as usize) * 16..];
    let nib = if k < 16 { qs[k] & 0xF } else { qs[k - 16] >> 4 };
    (LUT[nib as usize] as f32) * dl
}

#[test]
fn iq4xs_repack_exact() {
    let s1 = shard(1);
    if !s1.exists() {
        eprintln!("SKIP: {} not found", s1.display());
        return;
    }
    let mut paths = vec![s1];
    let s2 = shard(2);
    if s2.exists() {
        paths.push(s2);
    }
    let refs: Vec<&std::path::Path> = paths.iter().map(|p| p.as_path()).collect();
    let gguf = engine_gguf::GgufModel::open(&refs).expect("open gguf");

    let name = "blk.0.ffn_gate_exps.weight";
    let t = gguf.find(name).expect("gate tensor present");
    assert_eq!(t.dtype.id(), 23, "expected IQ4_XS (23), got {}", t.dtype.id());
    let dims: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
    assert_eq!(dims.len(), 3, "expected 3-D gate tensor");
    let hidden = dims[0];
    let inter = dims[1];
    let nexp = dims[2];

    let raw = gguf.tensor_data(name).expect("raw bytes");
    const BLOCK: usize = 136;
    assert_eq!(raw.len(), hidden * inter * BLOCK, "raw byte length");

    let numel = hidden * inter * nexp;
    let mut oracle = vec![0.0f32; numel];
    engine_quant::dequant_into(t.dtype.id(), raw, &mut oracle).expect("dequant");

    // Every expert, sampled positions (stride keeps it fast but covers all
    // subwindow/nibble combinations and the position range).
    let npos = hidden * inter;
    let mut checked = 0u64;
    for e in 0..nexp {
        for pos in (0..npos).step_by(251) {
            let (h, i) = (pos / inter, pos % inter);
            let b = h * inter + i;
            let block = &raw[b * BLOCK..b * BLOCK + BLOCK];
            let v = iq4xs_value(block, e);
            let want = oracle[b * nexp + e];
            assert_eq!(
                v.to_bits(),
                want.to_bits(),
                "mismatch e={e} h={h} i={i}: got {v} want {want}"
            );
            checked += 1;
        }
    }
    eprintln!("OK IQ4_XS repack bit-exact: {checked} (expert, position) pairs");
}

/// Q4_K split-layout dequant: value for expert `e` from one 144-byte block.
/// Mirrors dequant.cuh `dequant_win_q4_k` + `k4_scale_min` for a single value.
fn q4k_value(block: &[u8], e: usize) -> f32 {
    use engine_quant::floats::f16_to_f32;
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let w = e / 32; // sub-block (0..8)
    let k = e % 32; // value index within the sub-block
    let c = k / 8; // chunk (0..4)
    let i = k % 8; // byte within chunk
    let sk = w * 32 + c * 8;
    let chunk64 = sk >> 6;
    let half32 = (sk >> 5) & 1;
    let off32 = sk & 31;
    let idx = chunk64 * 2 + half32;
    let s = &block[4..16];
    let (sc, mn) = if idx < 4 {
        (s[idx] & 0x3F, s[idx + 4] & 0x3F)
    } else {
        (
            (s[idx + 4] & 0x0F) | ((s[idx - 4] >> 6) << 4),
            (s[idx + 4] >> 4) | ((s[idx] >> 6) << 4),
        )
    };
    let ds = d * sc as f32;
    let ms = dmin * mn as f32;
    let qbase = 16 + chunk64 * 32 + off32;
    let byte = block[qbase + i];
    let nib = if half32 == 1 { byte >> 4 } else { byte & 0xF };
    ds * nib as f32 - ms
}

#[test]
fn q4k_repack_exact() {
    let s1 = shard(1);
    if !s1.exists() {
        eprintln!("SKIP: {} not found", s1.display());
        return;
    }
    let mut paths = vec![s1];
    let s2 = shard(2);
    if s2.exists() {
        paths.push(s2);
    }
    let refs: Vec<&std::path::Path> = paths.iter().map(|p| p.as_path()).collect();
    let gguf = engine_gguf::GgufModel::open(&refs).expect("open gguf");

    let name = "blk.0.ffn_down_exps.weight";
    let t = gguf.find(name).expect("down tensor present");
    assert_eq!(t.dtype.id(), 12, "expected Q4_K (12), got {}", t.dtype.id());
    let dims: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
    let inter = dims[0];
    let hidden = dims[1];
    let nexp = dims[2];

    let raw = gguf.tensor_data(name).expect("raw bytes");
    const BLOCK: usize = 144;
    assert_eq!(raw.len(), inter * hidden * BLOCK, "raw byte length");

    let numel = inter * hidden * nexp;
    let mut oracle = vec![0.0f32; numel];
    engine_quant::dequant_into(t.dtype.id(), raw, &mut oracle).expect("dequant");

    let npos = inter * hidden;
    let mut checked = 0u64;
    for e in 0..nexp {
        for pos in (0..npos).step_by(251) {
            let (a, b) = (pos / hidden, pos % hidden);
            let blk = a * hidden + b;
            let block = &raw[blk * BLOCK..blk * BLOCK + BLOCK];
            let v = q4k_value(block, e);
            let want = oracle[blk * nexp + e];
            assert_eq!(
                v.to_bits(),
                want.to_bits(),
                "mismatch e={e} a={a} b={b}: got {v} want {want}"
            );
            checked += 1;
        }
    }
    eprintln!("OK Q4_K repack bit-exact: {checked} (expert, position) pairs");
}
