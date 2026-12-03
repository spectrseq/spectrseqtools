import pytest

from spectrseqtools.assets.rust_core import find_matches
from spectrseqtools.file_settings import load_alphabet


ENCODINGS = load_alphabet().get_column("encoding").to_list()


# TODO: Support Unicode nucleotide characters in the full alphabet
# `find_matches` operates on bytes and 90 out of 144 characters
# in the alphabet are non-ASCII and occupy multiple UTF-8 bytes.
# The test function below counts the occupied bytes.
@pytest.mark.parametrize("symbol", ENCODINGS)
def test_exact_match_for_alphabet_symbol(symbol):
    """Every encoded nucleotide should match itself."""
    end = len(symbol.encode("utf-8"))

    assert find_matches(symbol, [symbol], 0) == [[(0, end, 0)]], str(symbol)


MATCH_CASES = [
    # Exact match: start included, end excluded.
    ("ACGU", ["CG"], 0, [[(1, 3, 0)]]),
    # One substitution.
    ("ACGU", ["ACGA"], 1, [[(0, 4, 1)]]),
    # One adjacent swap.
    ("AGCU", ["ACGU"], 1, [[(0, 4, 1)]]),
    # Reject the swap when no errors are allowed.
    ("AGCU", ["ACGU"], 0, [[]]),
    # Insertions are disabled.
    ("GATTTACA", ["GATTACA"], 1, [[]]),
    # Return overlapping matches.
    ("AAAA", ["AA"], 0, [[(0, 2, 0), (1, 3, 0), (2, 4, 0)]]),
    # Preserve prediction order, including predictions without matches.
    ("ACGU", ["GU", "AC", "UU"], 0, [[(2, 4, 0)], [(0, 2, 0)], []]),
    # Empty prediction list.
    ("ACGU", [], 0, []),
    # Empty predictions retain their result entries.
    ("ACGU", ["", ""], 0, [[], []]),
    # Empty reference.
    ("", ["AC"], 0, [[]]),
    # Prediction longer than the reference.
    ("AC", ["ACGU"], 1, [[]]),
]


@pytest.mark.parametrize("reference,predictions,max_errors,expected", MATCH_CASES)
def test_find_match_cases(reference, predictions, max_errors, expected):
    assert find_matches(reference, predictions, max_errors) == expected
