"""Tests for `encode_dna_2bit` and `decode_dna_2bit`."""

import pixelator_core
import pytest


def test_encode_decode_dna_2bit() -> None:
    sequences = ["", "A", "ACGT", "ACGTACGTACGTACGTACGTACGTACGTACGT"]
    for seq in sequences:
        encoded = pixelator_core.encode_dna_2bit(seq)
        assert pixelator_core.decode_dna_2bit(encoded, len(seq)) == seq


def test_encode_dna_2bit_rejects_invalid_bases() -> None:
    with pytest.raises(ValueError):
        pixelator_core.encode_dna_2bit("AN")


def test_decode_dna_2bit_rejects_length_beyond_u64() -> None:
    with pytest.raises(ValueError):
        pixelator_core.decode_dna_2bit(0, 33)
