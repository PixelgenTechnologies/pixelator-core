//! Levenshtein (edit) distance between 2-bit-packed DNA sequences of at most
//! 32 bases, one `u64` each (same packing as [`crate::encoding::encode_dna_2bit`]).
//!
//! - [`levenshtein_distance_within`]: the whole-sequence (global) distance
//!   between two equal-length sequences, when it is within a bound.
//! - [`infix_levenshtein_matches`]: whether a pattern aligns to any substring of
//!   a text within a bound (infix, free end-gaps on the text side only).

use super::hamming::{SYMBOL_LOW_BITS, hamming_distance_within, symbol_mismatch_mask};

/// Levenshtein distance between two equal-length 2-bit-packed DNA sequences
/// when it is at most `max_distance`, or `None` when it is larger.
///
/// Both sequences must have the same length, at most 32 bases. Shorter
/// sequences are compared as if padded to 32 with `A` (code 0), which is how
/// they sit in a `u64`.
///
/// Bounds up to 2 take a constant-time path. Above that the cost is linear in
/// the number of bases from the first to the last difference.
pub fn levenshtein_distance_within(a: u64, b: u64, max_distance: u8) -> Option<u8> {
    // For equal lengths, one edit can only be a substitution.
    match max_distance {
        0..=1 => return hamming_distance_within(a, b, max_distance),
        2 => return levenshtein_distance_up_to_2(a, b),
        _ => {}
    }
    let mismatch_mask = symbol_mismatch_mask(a, b);
    if mismatch_mask == 0 {
        return Some(0);
    }
    // A common prefix or suffix does not change the edit distance, so the
    // padding does not either. Both are stripped, leaving the bases from the
    // first to the last mismatch, both included. The suffix count relies on the
    // top bit of each 2-bit slot being clear.
    let prefix = mismatch_mask.trailing_zeros() / 2;
    let length = (32 - mismatch_mask.leading_zeros() / 2 - prefix) as usize;
    let pattern = a >> (2 * prefix);
    let text = b >> (2 * prefix);
    let max_distance = u32::from(max_distance);

    // Row 0 grows by one per text base (`Boundary::Global`), so the score is
    // the distance between the two whole sequences. Column 0 is the distance
    // from the pattern to the empty text.
    let mut column = EditDistanceColumn::new(pattern, length, Boundary::Global);
    let mut score = length as u32;
    for j in 0..length {
        score = score.wrapping_add_signed(column.step(text >> (2 * j)));
        // The score moves by at most one per remaining column.
        let remaining = (length - j - 1) as u32;
        if score > max_distance + remaining {
            return None;
        }
    }
    (score <= max_distance).then_some(score as u8)
}

/// Returns whether the packed `pattern` (low `2 * pattern_len` bits, base 0 in
/// the lowest bits) aligns to any substring of the packed `text` (low
/// `2 * text_len` bits) within `max_distance` edits (substitutions and indels).
///
/// The pattern may match anywhere in the text, so this is not the end-to-end
/// distance; for that see [`levenshtein_distance_within`].
///
/// Both `pattern_len` and `text_len` must be ≤ 32. Takes one word step per text
/// base.
pub fn infix_levenshtein_matches(
    pattern: u64,
    pattern_len: usize,
    text: u64,
    text_len: usize,
    max_distance: u32,
) -> bool {
    debug_assert!(pattern_len <= 32 && text_len <= 32);

    // Empty pattern aligns to the empty text substring with zero edits.
    if pattern_len == 0 {
        return true;
    }

    // Score against the empty text prefix: every pattern base is a deletion.
    let mut score = pattern_len as u32;
    if score <= max_distance {
        return true;
    }

    // Myers' infix (semi-global) matching: after column `j`, `score` is the edit
    // distance from the whole pattern to the best text substring ending at `j`.
    // Row 0 stays 0 (`Boundary::Infix`), which lets the match start anywhere.
    let mut column = EditDistanceColumn::new(pattern, pattern_len, Boundary::Infix);
    for j in 0..text_len {
        score = score.wrapping_add_signed(column.step(text >> (2 * j)));

        if score <= max_distance {
            return true;
        }

        // The bottom-row score moves by at most one per column, so if even
        // driving it down every remaining column cannot reach the budget,
        // there is nothing left to find.
        let remaining = (text_len - j - 1) as u32;
        if score - max_distance > remaining {
            return false;
        }
    }

    false
}

// Constant-time check for the bound of 2.

/// Levenshtein distance between two equal-length 2-bit-packed DNA sequences
/// when it is at most 2, or `None` when it is larger.
fn levenshtein_distance_up_to_2(a: u64, b: u64) -> Option<u8> {
    // Two sequences of the same length need as many insertions as deletions to
    // turn one into the other, so they are within two edits exactly when
    // either they differ by at most two substitutions (Hamming <= 2), or one
    // insertion and one deletion, with no substitution, turn one into the
    // other. The second case is what a single indel inside a fixed-length UMI
    // window looks like: the bases after the indel shift by one, and one base
    // enters or leaves at the window's edge.
    //
    // Padding both sequences with the same suffix does not change their edit
    // distance, so this holds for any length up to 32.
    let mismatch_mask = symbol_mismatch_mask(a, b);
    let hamming = mismatch_mask.count_ones() as u8;
    if hamming <= 2 {
        return Some(hamming);
    }
    differ_by_indel_pair(a, b, mismatch_mask).then_some(2)
}

/// Whether `a` and `b` differ by an indel pair: one insertion plus one
/// deletion, with no substitution.
///
/// Takes the [`symbol_mismatch_mask`] of `a` and `b`, which must be non-zero.
fn differ_by_indel_pair(a: u64, b: u64, mismatch_mask: u64) -> bool {
    // The sequences then agree on a common prefix, agree with a one-base shift
    // in the middle, and agree again on a common suffix, which a few word-wide
    // bit operations check without a dynamic-programming table.
    //
    // Common prefix and suffix, in symbols. The suffix count uses the top bit
    // of each 2-bit slot being clear, which `symbol_mismatch_mask` guarantees.
    let prefix = mismatch_mask.trailing_zeros() / 2;
    let suffix = mismatch_mask.leading_zeros() / 2;
    // The shifted middle runs from the end of the prefix up to, but not
    // including, the base that leaves just before the suffix.
    let middle_end = 31 - suffix;
    if prefix >= middle_end {
        return true;
    }
    let middle = SYMBOL_LOW_BITS & ((1u64 << (2 * middle_end)) - 1) & !((1u64 << (2 * prefix)) - 1);
    // `a >> 2` lines `a[k + 1]` up with `b[k]`: `a` has the extra base at the
    // start of the middle and `b` has it at the end. `b >> 2` is the mirror.
    symbol_mismatch_mask(a >> 2, b) & middle == 0 || symbol_mismatch_mask(b >> 2, a) & middle == 0
}

// The bit-parallel column step shared by both entry points.
//
// Instead of filling an `(m+1)×(n+1)` dynamic-programming table, the vertical
// deltas of one column are packed into two `u64` bit vectors and advanced one
// text base at a time with word-wide bit operations. Each step reports how the
// score in the bottom row (the whole pattern) changed. The two entry points
// differ only in the bit shifted into row 0 of the horizontal deltas
// (`Boundary`): row 0 stays 0 for an infix search, and grows by one per text
// base for a global distance.
//
// The recurrences follow Hyyrö's D0 spelling of Myers' algorithm. This is not
// Wu–Manber/`agrep` NFA matching, and not Damerau (no transpositions).
//
// References:
//
// - Myers, G. (1999). A fast bit-vector algorithm for approximate string
//   matching based on dynamic programming. J. ACM 46(3):395–415.
//   <https://doi.org/10.1145/316542.316550>
// - Hyyrö, H. (2001). Explaining and Extending the Bit-Parallel Approximate
//   String Matching Algorithm of Myers. University of Tampere, Dept. of
//   Computer and Information Sciences, Report A-2001-10.
//   <https://researchportal.tuni.fi/en/publications/explaining-and-extending-the-bit-parallel-approximate-string-matc/>
//
// Name map (ours → Myers 1999 → Hyyrö 2001):
//
// - `peq` → Peq → Peq
// - `vp` → Pv → VP
// - `vn` → Mv → VN
// - `eq` → Eq → (pattern-match bits for the current text base)
// - `x` → Xv → Xv
// - `d0` → (related to Xh; D0 ≈ Xv | Xh) → D0
// - `hp` → Ph → HP
// - `hn` → Mh → HN

/// What row 0 of the table holds, which decides the bit shifted into it.
#[derive(Clone, Copy)]
enum Boundary {
    /// Row 0 stays 0: the pattern may start anywhere in the text (infix).
    Infix,
    /// Row 0 is the text prefix length: the whole pattern is aligned to the
    /// whole text (global edit distance).
    Global,
}

/// One column of the table for a fixed pattern, advanced one text base at a time.
struct EditDistanceColumn {
    /// `peq[c]` has bit `i` set when pattern base `i` has 2-bit code `c`.
    peq: [u64; 4],
    /// The low `pattern_len` bits. Masking after every `!` and `<<` keeps high
    /// garbage out of the `(Eq & VP) + VP` carry chain, which otherwise wraps
    /// around the word and corrupts the low bits.
    mask: u64,
    /// The bit of the last pattern base, whose delta moves the score.
    top_bit: u64,
    row_zero_delta: u64,
    vp: u64,
    vn: u64,
}

impl EditDistanceColumn {
    /// Column 0 for the low `pattern_len` bases of `pattern`, against the
    /// empty text: every pattern base is a deletion, so the score starts at
    /// `pattern_len`.
    ///
    /// `pattern_len` must be between 1 and 32.
    #[inline]
    fn new(pattern: u64, pattern_len: usize, boundary: Boundary) -> Self {
        debug_assert!((1..=32).contains(&pattern_len));
        let mut peq = [0u64; 4];
        for i in 0..pattern_len {
            peq[((pattern >> (2 * i)) & 0b11) as usize] |= 1 << i;
        }
        let mask = (1u64 << pattern_len) - 1;
        Self {
            peq,
            mask,
            top_bit: 1 << (pattern_len - 1),
            row_zero_delta: match boundary {
                Boundary::Infix => 0,
                Boundary::Global => 1,
            },
            vp: mask,
            vn: 0,
        }
    }

    /// Advances to the next column for a text base with 2-bit `code`, and
    /// returns the change of the bottom-row score: -1, 0 or 1.
    #[inline]
    fn step(&mut self, code: u64) -> i32 {
        let eq = self.peq[(code & 0b11) as usize];
        let x = eq | self.vn;
        let d0 = ((self.vp.wrapping_add(x & self.vp)) ^ self.vp) | x;
        let hn = self.vp & d0;
        let hp = self.vn | !(d0 | self.vp);

        let delta = if hp & self.top_bit != 0 {
            1
        } else if hn & self.top_bit != 0 {
            -1
        } else {
            0
        };

        let hp_shifted = ((hp << 1) | self.row_zero_delta) & self.mask;
        self.vn = hp_shifted & d0;
        self.vp = ((hn << 1) | !(hp_shifted | d0)) & self.mask;
        delta
    }
}

#[cfg(test)]
mod tests;
