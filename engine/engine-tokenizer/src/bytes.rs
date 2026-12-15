//! Byte-level BPE symbol tables (gpt2-style, shared by Qwen models).
//!
//! Bytes that are not "safe printable" map to code points starting at
//! U+0100; everything else maps to itself. Decode reverses the mapping.

/// byte -> symbol char, for all 256 byte values.
pub fn byte_to_symbol() -> [char; 256] {
    let mut table = ['\u{0}'; 256];
    let mut n = 0u32;
    for i in 0..=255u32 {
        let safe = (33..=126).contains(&i) || (161..=172).contains(&i) || (174..=255).contains(&i);
        table[i as usize] = if safe {
            char::from_u32(i).unwrap()
        } else {
            let c = char::from_u32(256 + n).unwrap();
            n += 1;
            c
        };
    }
    table
}

/// symbol char -> byte, for the inverse mapping (None for non-symbol chars).
pub fn symbol_to_byte() -> [Option<u8>; 0x200] {
    let mut table = [None; 0x200];
    let symbols = byte_to_symbol();
    for (b, &c) in symbols.iter().enumerate() {
        let cp = c as u32;
        if (cp as usize) < table.len() {
            table[cp as usize] = Some(b as u8);
        }
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_all_bytes() {
        let to_sym = byte_to_symbol();
        let to_byte = symbol_to_byte();
        for b in 0..=255u32 {
            let c = to_sym[b as usize];
            assert_eq!(to_byte[c as usize], Some(b as u8), "byte {b} -> {c:?}");
        }
    }

    #[test]
    fn printable_ascii_is_identity() {
        let to_sym = byte_to_symbol();
        assert_eq!(to_sym[b'A' as usize], 'A');
        assert_eq!(to_sym[b'z' as usize], 'z');
        // space maps to the byte symbol
        assert_eq!(to_sym[b' ' as usize], '\u{120}');
    }
}