use bio::pattern_matching::ukkonen::{unit_cost, Ukkonen};
use pyo3::prelude::*;

/// Find approximate match positions of sub-sequences within a reference sequence.
///
/// Matching allows for substitutions and adjacent swaps, up to a parameter max_errors
/// Substitutions and swaps each count as 1 error. Insertions and deletions are disabled.
/// Matching is case-sensitive and operates on UTF-8 bytes.
/// For UTF-8 sequences, returned offsets are byte positions.
/// For ASCII sequences, returned offsets are the character positions.
///
/// # Arguments
///
/// * ´reference´ - The full reference sequence to search
/// * ´predictions´ - List of predicted sub-sequences to locate within the reference
/// * ´max_errors´ - The maximum number of allowed substitutions or swaps per match
///
/// # Returns
///
/// ´(start, end_exclusive, errors)´ tuple:
/// * ´start´ - Zero-indexed position of the first-matched character
/// * ´end_exclusive´ - Zero-indexed position immediately after the last matched character
/// * ´errors´ - Number of substitutions and swaps in the match
///
/// # Example
///
/// For reference `"ACGU"`, predictions `["CG"]`, and `max_errors = 0`,
/// returns `[[(1, 3, 0)]]`. The match includes byte indices 1 (`C`)
/// and 2 (`G`); index 3 (`U`) is excluded.
#[pyfunction]
pub(crate) fn find_matches(
    reference: &str,
    predictions: Vec<String>,
    max_errors: usize,
) -> Vec<Vec<(usize, usize, usize)>> {
    let text = reference.as_bytes();

    let max_pattern_len = predictions
        .iter()
        .map(|prediction| prediction.len())
        .max()
        .unwrap_or(0);

    let mut ukkonen = Ukkonen::with_capacity(max_pattern_len, unit_cost);

    ukkonen.allow_indels(false);
    ukkonen.allow_swaps(true);

    let mut all_results = Vec::with_capacity(predictions.len());

    for prediction in predictions {
        let pattern = prediction.as_bytes();

        if pattern.is_empty() || pattern.len() > text.len() {
            all_results.push(Vec::new());
            continue;
        }

        let matches = ukkonen.find_all_end(pattern, text, max_errors.min(pattern.len()));

        let mut prediction_results = Vec::new();

        for (end, errors) in matches {
            let start = end + 1 - pattern.len();
            let end_exclusive = end + 1;

            prediction_results.push((start, end_exclusive, errors));
        }

        all_results.push(prediction_results);
    }

    all_results
}
