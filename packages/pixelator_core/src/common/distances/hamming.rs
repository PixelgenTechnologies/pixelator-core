/// Selects the low bit of each 2-bit symbol slot in a packed sequence.
pub(super) const SYMBOL_LOW_BITS: u64 = 0x5555_5555_5555_5555;

/// Bit mask of the symbols that differ between `a` and `b`.
///
/// Both are 2-bit-packed DNA, one base per 2-bit slot. Bit `2 * i` of the
/// result is set when base `i` differs, and every other bit is clear. So
/// `count_ones()` is the number of differing bases, and `trailing_zeros() / 2`
/// and `leading_zeros() / 2` are the lengths of the common prefix and suffix.
pub(super) fn symbol_mismatch_mask(a: u64, b: u64) -> u64 {
    // A slot of the XOR is non-zero exactly where the bases differ. Fold its
    // high bit onto its low bit, then keep only the low bits.
    let x = a ^ b;
    (x | (x >> 1)) & SYMBOL_LOW_BITS
}

/// Hamming distance between two 2-bit-packed DNA sequences (the number of
/// differing symbols; substitutions only, not Levenshtein) when it is at most
/// `max_distance`, or `None` when it is larger.
pub fn hamming_distance_within(a: u64, b: u64, max_distance: u8) -> Option<u8> {
    let distance = symbol_mismatch_mask(a, b).count_ones() as u8;
    (distance <= max_distance).then_some(distance)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::encode_dna_2bit;

    /// The unbounded distance, for tests that only care about its value.
    fn distance(a: u64, b: u64) -> u8 {
        hamming_distance_within(a, b, u8::MAX).expect("no bound can be exceeded")
    }

    #[test]
    fn hamming_distance_counts_symbol_mismatches() {
        let a = encode_dna_2bit(b"ACGTAC");
        let b = encode_dna_2bit(b"ACATAG");
        let c = encode_dna_2bit(b"TCATAG");

        assert_eq!(distance(a, b), 2);
        assert_eq!(distance(a, c), 3);
    }

    #[test]
    fn hamming_distance_is_symmetric_and_zero_for_equal_values() {
        let a = encode_dna_2bit(b"GATTACA");
        let b = encode_dna_2bit(b"GACTATA");

        assert_eq!(distance(a, a), 0);
        assert_eq!(distance(a, b), distance(b, a));
    }

    #[test]
    fn hamming_distance_counts_all_mismatches_for_same_length_sequences() {
        let a = encode_dna_2bit(b"AAAAAA");
        let b = encode_dna_2bit(b"TTTTTT");
        assert_eq!(distance(a, b), 6);
    }

    #[test]
    fn hamming_distance_within_respects_threshold_boundaries() {
        let a = encode_dna_2bit(b"ACGTAC");
        let b = encode_dna_2bit(b"ACATAG"); // distance 2
        let c = encode_dna_2bit(b"TCATAG"); // distance 3

        assert_eq!(hamming_distance_within(a, b, 2), Some(2));
        assert_eq!(hamming_distance_within(a, b, 3), Some(2));
        assert_eq!(hamming_distance_within(a, c, 2), None);
        assert_eq!(hamming_distance_within(a, c, 3), Some(3));
    }

    #[test]
    fn hamming_distance_within_matches_exact_distance_for_varied_inputs() {
        let pairs: [(&[u8], &[u8]); 5] = [
            (b"AAAAAAAA", b"AAAAAAAA"),
            (b"AAAAAAAA", b"AAAAAAAT"),
            (b"AAAAAAAA", b"AAAATTTT"),
            (b"ACGTACGT", b"TGCATGCA"),
            (b"GATTACAG", b"GACTATAG"),
        ];

        for (lhs, rhs) in pairs {
            let a = encode_dna_2bit(lhs);
            let b = encode_dna_2bit(rhs);
            let exact = distance(a, b);

            for threshold in 0..=8 {
                assert_eq!(
                    hamming_distance_within(a, b, threshold),
                    (exact <= threshold).then_some(exact)
                );
            }
        }
    }
}
