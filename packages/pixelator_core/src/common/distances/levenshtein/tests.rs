use super::*;
use crate::encoding::encode_dna_2bit;

/// Textbook dynamic-programming edit distance, as the reference.
fn edit_distance(a: &[u8], b: &[u8]) -> usize {
    let mut previous: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut current = vec![i; b.len() + 1];
        for j in 1..=b.len() {
            current[j] = (previous[j] + 1)
                .min(current[j - 1] + 1)
                .min(previous[j - 1] + usize::from(a[i - 1] != b[j - 1]));
        }
        previous = current;
    }
    previous[b.len()]
}

/// xorshift64, so the randomized test needs no extra dependency.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn base(&mut self) -> u8 {
        b"ACGT"[self.below(4)]
    }
}

/// Applies `edits` random substitutions, insertions or deletions to `a`,
/// then trims or fills with random bases back to `a`'s length, the way a
/// fixed-length UMI window is cut from a read.
fn mutate(rng: &mut Rng, a: &[u8], edits: usize) -> Vec<u8> {
    let mut b = a.to_vec();
    for _ in 0..edits {
        match rng.below(3) {
            0 if !b.is_empty() => {
                let i = rng.below(b.len());
                b[i] = rng.base();
            }
            1 => {
                let i = rng.below(b.len() + 1);
                let base = rng.base();
                b.insert(i, base);
            }
            _ if !b.is_empty() => {
                let i = rng.below(b.len());
                b.remove(i);
            }
            _ => {}
        }
    }
    while b.len() < a.len() {
        b.push(rng.base());
    }
    b.truncate(a.len());
    b
}

mod bounded {
    use super::*;

    fn distance(a: &[u8], b: &[u8], max_distance: u8) -> Option<u8> {
        levenshtein_distance_within(encode_dna_2bit(a), encode_dna_2bit(b), max_distance)
    }

    #[test]
    fn equal_sequences_are_distance_zero() {
        assert_eq!(distance(b"ACGTACGT", b"ACGTACGT", 0), Some(0));
    }

    #[test]
    fn two_indels_shift_a_stretch_by_two() {
        // Two bases inserted after position 4 and the last two bases dropped:
        // two insertions and two deletions.
        let a = b"ACGTACGTACGTACGTACGTACGTACGT";
        let b = b"ACGTTTACGTACGTACGTACGTACGTAC";
        assert_eq!(distance(a, b, 3), None);
        assert_eq!(distance(a, b, 4), Some(4));
        assert_eq!(distance(a, b, 10), Some(4));
    }

    #[test]
    fn shift_with_a_substitution_is_three_edits() {
        // A one-base shift of the whole window plus a substitution inside it,
        // which the bound-2 check rejects.
        assert_eq!(distance(b"ACGTTGCAAC", b"CGTAGCAACG", 2), None);
        assert_eq!(distance(b"ACGTTGCAAC", b"CGTAGCAACG", 3), Some(3));
    }

    #[test]
    fn full_32_base_words_use_every_symbol() {
        let a = b"ACGTACGTACGTACGTACGTACGTACGTACGT";
        let b = b"GTACGTACGTACGTACGTACGTACGTACGTAC";
        assert_eq!(distance(a, b, 4), Some(4));
        assert_eq!(distance(a, b, 3), None);
    }

    #[test]
    fn agrees_with_dynamic_programming_on_random_pairs() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for round in 0..100_000 {
            let length = [4, 10, 16, 28, 28, 28, 32][round % 7];
            let a: Vec<u8> = (0..length).map(|_| rng.base()).collect();
            let b = if round % 10 == 0 {
                (0..length).map(|_| rng.base()).collect()
            } else {
                let edits = 1 + rng.below(6);
                mutate(&mut rng, &a, edits)
            };
            let expected = edit_distance(&a, &b);
            for max_distance in 0..=8u8 {
                let expected = (expected <= usize::from(max_distance)).then_some(expected as u8);
                assert_eq!(
                    distance(&a, &b, max_distance),
                    expected,
                    "{} vs {} within {max_distance}",
                    String::from_utf8_lossy(&a),
                    String::from_utf8_lossy(&b)
                );
            }
        }
    }
}

mod bound_two {
    use super::*;

    fn distance(a: &[u8], b: &[u8]) -> Option<u8> {
        levenshtein_distance_up_to_2(encode_dna_2bit(a), encode_dna_2bit(b))
    }

    #[test]
    fn substitutions_count_as_hamming_up_to_two() {
        assert_eq!(distance(b"ACGTACGT", b"ACGTACGT"), Some(0));
        assert_eq!(distance(b"ACGTACGT", b"ACCTACGT"), Some(1));
        assert_eq!(distance(b"ACGTACGT", b"ACCTACCT"), Some(2));
        assert_eq!(distance(b"ACGTACGT", b"TCCTACCT"), None);
    }

    #[test]
    fn indel_inside_the_window_is_two_edits_but_not_within_hamming_two() {
        // An extra T after position 4 shifts the rest right, and the last base
        // leaves the window: one insertion plus one deletion at the end.
        let a = b"ACGTACGTACGTACGTACGTACGTACGT";
        let b = b"ACGTTACGTACGTACGTACGTACGTACG";
        let (pa, pb) = (encode_dna_2bit(a), encode_dna_2bit(b));
        assert_eq!(hamming_distance_within(pa, pb, 2), None);
        assert_eq!(levenshtein_distance_up_to_2(pa, pb), Some(2));
        assert_eq!(levenshtein_distance_up_to_2(pb, pa), Some(2));
    }

    #[test]
    fn whole_window_shift_by_one_is_two_edits() {
        // The first base is lost and a new one enters at the end.
        assert_eq!(distance(b"ACGTTGCAAC", b"CGTTGCAACG"), Some(2));
    }

    #[test]
    fn insertion_and_deletion_at_both_inner_positions() {
        // Insert G after position 2 and delete the C at position 6.
        assert_eq!(distance(b"AATTACTTAA", b"AATGTATTAA"), Some(2));
    }

    #[test]
    fn shift_with_an_extra_substitution_is_more_than_two_edits() {
        // As the whole-window shift above, plus a substitution in the middle.
        assert_eq!(distance(b"ACGTTGCAAC", b"CGTAGCAACG"), None);
    }

    #[test]
    fn full_32_base_words_use_every_symbol() {
        let a = b"ACGTACGTACGTACGTACGTACGTACGTACGT";
        let b = b"CGTACGTACGTACGTACGTACGTACGTACGTA";
        assert_eq!(distance(a, b), Some(2));
        let c = b"GGGGACGTACGTACGTACGTACGTACGTACGT";
        assert_eq!(distance(a, c), None);
    }

    #[test]
    fn agrees_with_dynamic_programming_on_random_pairs() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for round in 0..200_000 {
            let length = [4, 10, 16, 28, 28, 28, 32][round % 7];
            let a: Vec<u8> = (0..length).map(|_| rng.base()).collect();
            let b = if round % 10 == 0 {
                (0..length).map(|_| rng.base()).collect()
            } else {
                let edits = 1 + rng.below(3);
                mutate(&mut rng, &a, edits)
            };
            let expected = edit_distance(&a, &b);
            let expected = (expected <= 2).then_some(expected as u8);
            assert_eq!(
                distance(&a, &b),
                expected,
                "{} vs {}",
                String::from_utf8_lossy(&a),
                String::from_utf8_lossy(&b)
            );
        }
    }
}

mod infix {
    use super::*;

    fn matches(pattern: &[u8], text: &[u8], k: u32) -> bool {
        infix_levenshtein_matches(
            encode_dna_2bit(pattern),
            pattern.len(),
            encode_dna_2bit(text),
            text.len(),
            k,
        )
    }

    #[test]
    fn exact_substring_matches_at_zero_edits() {
        assert!(matches(b"ACGTACGT", b"ACGTACGT", 0));
        assert!(matches(b"ACGTACGT", b"TTTTACGTACGTTTT", 0));
    }

    #[test]
    fn single_substitution_needs_one_edit() {
        // Best substring "ACGTACCT" is one substitution from the pattern.
        assert!(!matches(b"ACGTACGT", b"TTTTACGTACCTTTT", 0));
        assert!(matches(b"ACGTACGT", b"TTTTACGTACCTTTT", 1));
    }

    #[test]
    fn single_deletion_needs_one_edit() {
        // Text "ACT" is the pattern "ACGT" with the G deleted.
        assert!(!matches(b"ACGT", b"ACT", 0));
        assert!(matches(b"ACGT", b"ACT", 1));
    }

    #[test]
    fn single_insertion_needs_one_edit() {
        // Text substring "ACAGT" is the pattern "ACGT" with an extra A inserted;
        // "ACGT" itself is not a contiguous substring here.
        assert!(!matches(b"ACGT", b"GGACAGTGG", 0));
        assert!(matches(b"ACGT", b"GGACAGTGG", 1));
    }

    #[test]
    fn distant_pattern_rejected_under_small_budget() {
        // "ACGTACGT" vs an all-G text: G matches only at pattern indices 2 and 6,
        // so at least six substitutions are required.
        assert!(!matches(b"ACGTACGT", b"GGGGGGGG", 1));
        assert!(!matches(b"ACGTACGT", b"GGGGGGGG", 5));
        assert!(matches(b"ACGTACGT", b"GGGGGGGG", 6));
    }

    #[test]
    fn empty_text_needs_full_length_deletions() {
        // With no text, the only alignment deletes every pattern base.
        assert!(!matches(b"ACGT", b"", 3));
        assert!(matches(b"ACGT", b"", 4));
    }

    #[test]
    fn empty_pattern_always_matches() {
        // Empty pattern aligns to the empty substring with zero edits.
        assert!(matches(b"", b"", 0));
        assert!(matches(b"", b"ACGT", 0));
    }

    #[test]
    fn budget_at_least_pattern_length_matches_without_scan() {
        // Score starts at m; if max_distance >= m the empty alignment already wins.
        // Homopolymer vs its complement has infix distance m, so k = m-1 fails.
        assert!(!matches(b"AAAA", b"CCCC", 3));
        assert!(matches(b"AAAA", b"CCCC", 4));
    }

    #[test]
    fn exact_match_at_text_start_and_end() {
        assert!(matches(b"ACGT", b"ACGTTTTT", 0));
        assert!(matches(b"ACGT", b"TTTTACGT", 0));
        // Near-miss only at the opposite end still fails at zero edits.
        assert!(!matches(b"ACGT", b"ACGCTTTT", 0));
        assert!(!matches(b"ACGT", b"TTTTACGC", 0));
    }

    #[test]
    fn two_substitutions_need_two_edits() {
        // Best substring "ACCTACCT" differs from "ACGTACGT" at two sites.
        assert!(!matches(b"ACGTACGT", b"TTTTACCTACCTTTTT", 1));
        assert!(matches(b"ACGTACGT", b"TTTTACCTACCTTTTT", 2));
    }

    #[test]
    fn substitution_plus_deletion_needs_two_edits() {
        // "ATT" from "ACGT": delete C and substitute G→T (length gap blocks any
        // single-edit path).
        assert!(!matches(b"ACGT", b"GGATTGG", 1));
        assert!(matches(b"ACGT", b"GGATTGG", 2));
    }

    #[test]
    fn length_32_exact_and_near_miss() {
        let pattern = b"ACGTACGTACGTACGTACGTACGTACGTACGT";
        assert_eq!(pattern.len(), 32);
        assert!(matches(pattern, pattern, 0));

        // One substitution in the middle of an otherwise exact text.
        let mut near = pattern.to_vec();
        near[16] = b'T'; // was A
        assert!(!matches(pattern, &near, 0));
        assert!(matches(pattern, &near, 1));

        // Unrelated length-32 text needs many edits; reject under a tight budget.
        let distant = b"GGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGG";
        assert!(!matches(pattern, distant, 1));
    }

    #[test]
    fn repeated_bases_exercise_multi_bit_peq() {
        // Homopolymer pattern: peq[A] has several bits set.
        assert!(matches(b"AAAA", b"AAAA", 0));
        // One deletion short of the pattern.
        assert!(!matches(b"AAAA", b"AAA", 0));
        assert!(matches(b"AAAA", b"AAA", 1));
        // One insertion; exact "AAAA" is still a substring of "AAAAA".
        assert!(matches(b"AAAA", b"AAAAA", 0));
    }

    #[test]
    fn infix_match_ignores_flanking_text() {
        // Pattern is an interior exact substring; free end-gaps on the text side.
        assert!(matches(b"ACGT", b"TTTTACGTAAAA", 0));
        // Same pattern is not a prefix or suffix of the full text.
        assert!(!b"TTTTACGTAAAA".starts_with(b"ACGT"));
        assert!(!b"TTTTACGTAAAA".ends_with(b"ACGT"));
    }
}
