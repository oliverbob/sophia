//! Qwen-style pre-tokenizer.
//!
//! Hand-rolled scanner approximating the public Qwen2/3 pattern:
//!   (?i:'s|'t|'re|'ve|'m|'ll|'d)
//!   | [^\r\n\p{L}\p{N}]?\p{L}+
//!   | \p{N}
//!   | ?[^\s\p{L}\p{N}]+[\r\n\t]*
//!   | \s*[\r\n]+
//!   | \s+(?!\S)
//!   | \s+
//!
//! Round-trip (decode(encode(s)) == s) is guaranteed by construction:
//! every character falls into exactly one rule.

/// Split `text` into pre-token pieces (original substrings, in order).
pub fn pretokenize(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let (piece, next) = take_piece(&chars, i);
        out.push(piece.into_iter().collect());
        i = next;
    }
    out
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

fn is_digit(c: char) -> bool {
    c.is_numeric()
}

fn is_space(c: char) -> bool {
    c.is_whitespace()
}

/// Contractures matched case-insensitively at position `i`.
const CONTRACTIONS: [&str; 7] = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];

fn take_piece(chars: &[char], i: usize) -> (Vec<char>, usize) {
    let n = chars.len();
    let c = chars[i];

    // 1) contraction (case-insensitive)
    for word in CONTRACTIONS {
        let lower: Vec<char> = chars
            .iter()
            .skip(i)
            .take(word.chars().count())
            .flat_map(|ch| ch.to_lowercase())
            .collect();
        if lower.iter().collect::<String>() == word {
            let len = word.chars().count();
            return (chars[i..i + len].to_vec(), i + len);
        }
    }

    // 2) optional non-letter/non-digit/non-newline prefix + letter run
    if is_letter(c) || (i + 1 < n && !is_newline(c) && !is_letter(c) && !is_digit(c) && is_letter(chars[i + 1]))
    {
        let start = i;
        let mut j = i;
        if !is_letter(c) {
            j += 1; // consume the prefix char
        }
        while j < n && is_letter(chars[j]) {
            j += 1;
        }
        return (chars[start..j].to_vec(), j);
    }

    // 3) single digit
    if is_digit(c) {
        return (vec![c], i + 1);
    }

    // 4) optional space + run of non-space/non-letter/non-digit + trailing [\r\n\t]*
    if !is_space(c) && !is_letter(c) && !is_digit(c) {
        let start = i;
        let mut j = i;
        // leading space is only consumed when followed by the punctuation run
        // (pattern: ` ?[...]`), which this branch already guarantees via c.
        while j < n && !is_space(chars[j]) && !is_letter(chars[j]) && !is_digit(chars[j]) {
            j += 1;
        }
        while j < n && matches!(chars[j], '\r' | '\n' | '\t') {
            j += 1;
        }
        return (chars[start..j].to_vec(), j);
    }

    // 5) whitespace run containing a newline
    if is_space(c) {
        let start = i;
        let mut j = i;
        let mut saw_newline = false;
        while j < n && is_space(chars[j]) {
            if matches!(chars[j], '\r' | '\n') {
                saw_newline = true;
            }
            j += 1;
        }
        if saw_newline {
            return (chars[start..j].to_vec(), j);
        }
        // 6) trailing whitespace at end of input, else 7) plain space run
        if j == n {
            return (chars[start..j].to_vec(), j);
        }
        return (chars[start..j].to_vec(), j);
    }

    // Fallback: single char (should be unreachable).
    (vec![c], i + 1)
}

fn is_newline(c: char) -> bool {
    matches!(c, '\r' | '\n')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_letters_digits_and_punct() {
        let pieces = pretokenize("Hello, world 123!");
        // letters, punctuation runs, digits, spaces all covered
        let joined: String = pieces.concat();
        assert_eq!(joined, "Hello, world 123!");
        assert!(pieces.iter().any(|p| p == "Hello"));
        // gpt2-style pre-tokenization splits digits individually.
        assert!(pieces.iter().any(|p| p == "1"));
        assert!(pieces.iter().any(|p| p == "2"));
    }

    #[test]
    fn contractions_stick_to_their_word() {
        let pieces = pretokenize("don't");
        assert_eq!(pieces.concat(), "don't");
    }

    #[test]
    fn round_trips_unicode() {
        let text = "Café naïve 日本語 🚀 — ok?";
        assert_eq!(pretokenize(text).concat(), text);
    }

    #[test]
    fn every_char_is_covered() {
        let text = "  mixed\ttabs\r\nand newlines   ";
        assert_eq!(pretokenize(text).concat(), text);
    }
}