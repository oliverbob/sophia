//! BPE encode/decode over the vocab + merge ranks.

use crate::bytes::{byte_to_symbol, symbol_to_byte};
use crate::pretokenize::pretokenize;
use crate::vocab::Vocab;

/// Encode text to token ids.
pub fn encode(vocab: &Vocab, text: &str) -> Vec<u32> {
    let symbols = byte_to_symbol();
    let mut ids = Vec::new();
    for piece in pretokenize(text) {
        // Map each byte of the piece to its symbol char.
        let mut symbols_str = String::with_capacity(piece.len());
        for b in piece.as_bytes() {
            symbols_str.push(symbols[*b as usize]);
        }
        let mut units: Vec<String> = symbols_str.chars().map(|c| c.to_string()).collect();
        apply_merges(&mut units, vocab);
        for unit in units {
            // Every resulting unit must be a known token; unknown units are
            // a vocab/model mismatch and become token 0 rather than panics.
            match vocab.token_id(&unit) {
                Some(id) => ids.push(id),
                None => ids.push(0),
            }
        }
    }
    ids
}

/// Repeatedly merge the highest-ranked adjacent pair until no pair merges
/// (in place).
fn apply_merges(units: &mut Vec<String>, vocab: &Vocab) {
    loop {
        let mut best: Option<(usize, u32)> = None;
        for i in 0..units.len().saturating_sub(1) {
            if let Some(rank) = vocab.merge_rank(&units[i], &units[i + 1]) {
                if best.is_none_or(|(_, best_rank)| rank < best_rank) {
                    best = Some((i, rank));
                }
            }
        }
        match best {
            Some((i, _)) => {
                let mut merged = units[i].clone();
                merged.push_str(&units[i + 1]);
                units[i] = merged;
                units.remove(i + 1);
            }
            None => break,
        }
    }
}

/// Decode token ids back to text (byte symbols mapped back, then UTF-8).
pub fn decode(vocab: &Vocab, ids: &[u32]) -> String {
    let inverse = symbol_to_byte();
    let mut bytes: Vec<u8> = Vec::new();
    for &id in ids {
        if let Some(token) = vocab.token_str(id) {
            for c in token.chars() {
                let cp = c as u32;
                match inverse.get(cp as usize) {
                    Some(Some(b)) => bytes.push(*b),
                    // Non-symbol chars pass through as their UTF-8 bytes.
                    _ => {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_picks_highest_rank_pair() {
        // Synthetic vocab: merges a+b (rank 0), then ab+c (rank 1).
        let vocab = Vocab::for_test(
            vec!["a".into(), "b".into(), "c".into(), "ab".into(), "abc".into()],
            vec!["a b".into(), "ab c".into()],
        );
        let mut units = vec!["a".to_string(), "b".into(), "c".to_string()];
        apply_merges(&mut units, &vocab);
        assert_eq!(units, vec!["abc".to_string()]);
    }

    #[test]
    fn decode_maps_symbols_back() {
        // Symbol for space is U+0120; decode must turn it back into b' '.
        let symbols = byte_to_symbol();
        let space_symbol = symbols[b' ' as usize];
        let vocab = Vocab::for_test(
            vec!["x".into(), format!("{space_symbol}y")],
            vec![],
        );
        let decoded = decode(&vocab, &[1]);
        assert_eq!(decoded, " y");
    }
}