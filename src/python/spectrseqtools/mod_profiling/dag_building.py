from collections import defaultdict
from itertools import permutations
import networkx as nx
from functools import lru_cache
import polars as pl

from spectrseqtools.assets.rust_core import find_matches
from spectrseqtools.mod_profiling.reference_sequence import representative_encoded_sequence

MAX_COMP_LEN = 2
CANONICALIZE_SEQUENCE = True

def find_matches_unicode(reference, predictions, max_errors):
    """Match Unicode nucleotide symbols, translate into integers, and run rust-bio Ukkonen"""
    predictions = list(predictions)

    if not any(predictions):
        return [[] for _ in predictions]

    symbols = set(reference)
    for prediction in predictions:
        symbols.update(prediction)

    # Translate Unicode symbols into integers by its index 
    # to handle non-ASCII symbols in rust-bio Ukkonen
    translation = {
        ord(symbol): index
        for index, symbol in enumerate(sorted(symbols))
    }

    matches = find_matches(
        reference.translate(translation),
        [prediction.translate(translation) for prediction in predictions],
        max_errors,
    )
    return matches

def extract_compositions(pair, predictor, max_comp_len=MAX_COMP_LEN):
    inferrer = predictor.inferrer
    alphabet = inferrer.alphabet
    
    obs_masses = [
        pair["observed_mass"],
        pair["observed_mass_right"],
    ]

    target, threshold = inferrer.error.set_target(
        su_mass=pair["mass_difference"],
        obs_masses=obs_masses,
    )

    # Skip gaps outside the possible mass range, allowing for uncertainty.
    if (
        target + threshold < alphabet.min.mass
        or target - threshold > max_comp_len * alphabet.max.mass
    ):
        return []

    compositions = inferrer.infer_compositions(
        mass=pair["mass_difference"],
        obs_masses=obs_masses,
    ).compositions

    return [
        list(comp)
        for comp in compositions
        if 1 <= len(comp) <= max_comp_len
    ]

def build_fragment_graph(fragment_cross_join):
    """Build a mass-node DAG with compositions stored on each edge."""
    graph = nx.DiGraph()

    columns = [
        "integer_mass",
        "integer_mass_right",
        "standard_unit_mass",
        "standard_unit_mass_right",
        "compositions",
    ]

    for row in fragment_cross_join.select(columns).iter_rows(named=True):
        # Compositions are unordered; canonicalize and remove duplicates.
        compositions = {
            tuple(sorted(comp))
            for comp in (row["compositions"] or [])
            if comp
        }

        if not compositions:
            continue

        source = int(row["integer_mass"])
        target = int(row["integer_mass_right"])

        if source >= target:
            raise ValueError(
                "Edges must connect a lower integer mass to a higher one."
            )

        source_mass = float(row["standard_unit_mass"])
        target_mass = float(row["standard_unit_mass_right"])

        graph.add_node(source, standard_unit_mass=source_mass)
        graph.add_node(target, standard_unit_mass=target_mass)

        # Preserve compositions from earlier rows describing this edge.
        if graph.has_edge(source, target):
            compositions.update(
                tuple(comp)
                for comp in graph[source][target]["compositions"]
            )

        graph.add_edge(
            source,
            target,
            mass_difference=target_mass - source_mass,
            compositions=[list(comp) for comp in sorted(compositions)],
        )

    return graph

def make_reference_filter(
    reference_ids, alphabet, max_errors=1, min_length=6
):
    reference = representative_encoded_sequence(reference_ids, canonicalize = CANONICALIZE_SEQUENCE)

    # # Snapshot the encoding for this predictor's alphabet indices.
    index_to_symbol = tuple(
        alphabet.get(i).names[0]
        for i in range(len(alphabet))
    )

    @lru_cache(maxsize=100_000)
    def keep(sequence):
        # Short sequences provide little discrimination.
        if len(sequence) < min_length:
            return True

        prediction = representative_encoded_sequence(
            [index_to_symbol[i] for i in sequence],
            canonicalize = CANONICALIZE_SEQUENCE
        )

        return any(
            find_matches_unicode(
                reference, [prediction, prediction[::-1]], max_errors
            )
        )

    return keep

def source_sink_sequences(G, keep, prepend=True, max_states=30_000):
    """Return {(source, sink): set of nucleotide-index tuples}."""
    states = defaultdict(set)
    results = defaultdict(set)

    for node in nx.topological_sort(G):
        if G.in_degree(node) == 0:
            states[node].add((node, ()))

        current = states.pop(node, set())

        if G.out_degree(node) == 0:
            for source, sequence in current:
                results[source, node].add(sequence)
            continue

        for target, data in G[node].items():
            blocks = {
                ordering
                for comp in data["compositions"] if comp
                for ordering in permutations(comp)
            }

            for source, prefix in current:
                for block in blocks:
                    sequence = (
                        block + prefix if prepend else prefix + block
                    )

                    if not keep(sequence):
                        continue

                    states[target].add((source, sequence))

                    if len(states[target]) > max_states:
                        raise ValueError(
                            f"More than {max_states} sequence states "
                            f"at node {target}; restrict the graph."
                        )

    return dict(results)

def candidates_to_df_predictions(
    candidates, alphabet_names, target_sequence, *,
    grp_number, ms1_info,
    fragmentation, max_errors=1, min_length=7,
):
    match_dtype = pl.List(pl.Struct({
        "start": pl.Int64,
        "end_exclusive": pl.Int64,
        "errors": pl.Int64,
    }))

    schema = {
        "prediction_id": pl.String,
        "seq_prediction": pl.List(pl.String),
        "wildcard_sizes": pl.List(pl.Int64),
        "intact_mass": pl.Float64,
        "min_scan_time": pl.Float64,
        "max_scan_time": pl.Float64,
        "digested_sequence": pl.String,
        "reference_start_idx": pl.List(pl.Int64),
        "five_prime_end": pl.String,
        "three_prime_end": pl.String,
        "theo_digested_seq_mass": pl.Float64,
        "digested_seq_ppm_error": pl.Float64,
        "fragmentation": pl.String,
        "forward_matches": match_dtype,
        "backward_matches": match_dtype,
    }

    sequences = sorted({
        tuple(sequence)
        for group in candidates.values()
        for sequence in group
        if len(sequence) >= min_length
    })

    if not sequences:
        return pl.DataFrame(schema=schema)

    target_ids = list(
        getattr(target_sequence, "sequence", target_sequence)
    )
    reference = representative_encoded_sequence(target_ids, canonicalize = CANONICALIZE_SEQUENCE)
    
    predictions = [
        [alphabet_names[idx][0] for idx in sequence]
        for sequence in sequences
    ]
    encoded = [
        representative_encoded_sequence(prediction, canonicalize = CANONICALIZE_SEQUENCE)
        for prediction in predictions
    ]

    # Batch forward and backward alignment.
    queries = [
        query
        for prediction in encoded
        for query in (prediction, prediction[::-1])
    ]
    matches = find_matches_unicode(reference, queries, max_errors)

    def parse_matches(hits):
        global_hits = sorted({
            (offset + start, offset + end, errors)
            for offset in ms1_info["reference_start_idx"]
            for start, end, errors in hits
        })

        return [
            {
                "start": start,
                "end_exclusive": end,
                "errors": errors,
            }
            for start, end, errors in global_hits
        ]

    records = []

    for index, prediction in enumerate(predictions):
        forward, backward = matches[2 * index:2 * index + 2]

        if not forward and not backward:
            continue

        records.append({
            "prediction_id": (
                f"{grp_number}_{fragmentation}_{len(records)}"
            ),
            "seq_prediction": prediction,
            "wildcard_sizes": [0] * len(prediction),
            "intact_mass": ms1_info["intact_mass"],
            "min_scan_time": ms1_info["min_window_time"],
            "max_scan_time": ms1_info["max_window_time"],
            "digested_sequence": ms1_info["digested_sequence"],
            "reference_start_idx": ms1_info["reference_start_idx"],
            "five_prime_end": ms1_info["five_prime_end"],
            "three_prime_end": ms1_info["three_prime_end"],
            "theo_digested_seq_mass": ms1_info["theo_digested_seq_mass"],
            "digested_seq_ppm_error": ms1_info["digested_seq_ppm_error"],
            "fragmentation": fragmentation,
            "forward_matches": parse_matches(forward),
            "backward_matches": parse_matches(backward),
        })

    return pl.DataFrame(records, schema=schema)
