# -*- coding: utf-8 -*-
"""Prediction of sequence and fragments."""

import multiprocessing as mp
from typing import List, Set, Tuple

import polars as pl
import tqdm
import yaml
from loguru import logger

from spectrseqtools.dataclasses import (
    FilterParameters,
    Prediction,
    PredictionFileSettings,
    Sequence,
    SequenceInformation,
    SolverParameters,
)
from spectrseqtools.enums import SolverType
from spectrseqtools.error_calculator import ErrorCalculator
from spectrseqtools.fragments import RawFragments, StandardUnitFragments
from spectrseqtools.nucleotide_alphabet import NucleotideAlphabet
from spectrseqtools.parsers import PredictionOptions
from spectrseqtools.prediction.composition_inference import MatrixBasedInferrer
from spectrseqtools.prediction.fragment_classification import FragmentClassifier
from spectrseqtools.prediction.sequence_inference import LinearProgramInstance
from spectrseqtools.prediction.skeleton_building import SkeletonBuilder
from spectrseqtools.prediction.traceback_matrix import TracebackMatrix
from spectrseqtools.sequence_length import SequenceLengthEstimator


class Predictor:
    """Class to predict sequences (and corresponding fragments) in mixture."""

    def __init__(self, options: PredictionOptions):
        # Set parameters for LP solver
        self.solver_params = SolverParameters(
            solver=select_solver(options.solver),
            threads=1,
            msg=False,
            time_limit_short=options.lp_timeout_short,
            time_limit_long=options.lp_timeout_long,
        )

        # Set file-related settings
        self.file_settings = PredictionFileSettings(
            input_path=options.fragments,
            meta_path=options.meta,
            alphabet_path=options.alphabet,
            output_dir=options.output_dir,
            predicted_fragment_path=options.fragment_predictions,
            sequence_path=options.sequence_prediction,
        )

        # Initialize error calculator with desired metric
        error_calculator = ErrorCalculator.with_metric(
            metric=options.error_metric,
            tolerance=options.tolerance,
            decimal_places=options.num_decimal_places,
        )

        # Initialize fragment classifier
        self.classifier = FragmentClassifier(
            file_path=self.file_settings.meta_path,
            error=error_calculator,
            reduced=options.reduce_fragmentation_dict,
        )

        with open(self.file_settings.meta_path, "r", encoding="utf-8") as f:
            meta = yaml.safe_load(f)

        # Set intensity cutoff
        intensity_cutoff = None
        if "intensity_cutoff" in meta:
            intensity_cutoff = meta["intensity_cutoff"]

        # Set filter parameters
        self.filter_params = FilterParameters(
            intensity_cutoff=intensity_cutoff,
            cutoff_percentile=options.intensity_cutoff_percentile,
            nuc_weight_factor=options.composition_filter_weight_factor,
        )

        print("Intensity cutoff percentile:", self.filter_params.cutoff_percentile)

        self.options = options

    def predict(self) -> List[str]:
        """Predict all sequences from file."""
        # Initialize list of nucleotide alphabets
        alphabets = NucleotideAlphabet.from_file_multi(
            modification_rate=self.options.modification_rate,
            input_path=self.file_settings.alphabet_path,
            error=self.classifier.error,
        )
        alph_indices = [alph.group_idx for alph in alphabets]

        # Initialize list of raw fragments
        raw_fragments = RawFragments.from_file(
            input_path=self.file_settings.raw_fragment_path
        )
        frag_indices = [frag.group_idx for frag in raw_fragments]

        # Ensure alphabets and fragment lists match
        if alph_indices != frag_indices:
            raise Exception("MS1 mass groups of fragments and alphabets differ!")

        # Predict sequences via pooling
        # NOTE: Use "spawn" (instead of default "fork") to avoid Polars deadlock
        pool = mp.get_context("spawn").Pool(
            min(self.options.threads, len(alph_indices))
        )
        results = [
            pool.apply_async(
                self.predict_sequence,
                args=[
                    idx,
                    alphabets[alph_indices.index(idx)],
                    raw_fragments[frag_indices.index(idx)],
                ],
            )
            for idx in alph_indices
        ]
        pool.close()
        pool.join()

        # TODO: Check whether progress bar is working correctly
        results = [
            res.get()
            for res in tqdm.tqdm(
                results, desc="Predict sequences in mixture", total=len(results)
            )
        ]

        # Unpack results
        all_su_fragments = []
        all_pred_fragments = []
        all_pred_sequences = []

        # TODO: Add new result class for easier unpacking
        for res in results:
            if res[0] is not None:
                all_su_fragments.append(res[0])
            if res[1] is not None:
                all_pred_fragments.append(res[1])
            if res[2] is not None:
                all_pred_sequences.append(res[2])

        # Collect and concatenate prediction fragments and sequences
        su_fragments = pl.concat(all_su_fragments)
        pred_fragments = pl.concat(all_pred_fragments)
        pred_sequences = pl.concat(all_pred_sequences)

        # Save SU-fragments
        su_fragments.write_csv(
            self.file_settings.su_fragment_path,
            separator="\t",
        )

        # Save prediction results
        pred_sequences.write_csv(self.file_settings.sequence_path, separator="\t")
        pred_fragments.write_csv(
            self.file_settings.predicted_fragment_path, separator="\t"
        )

        if len(alph_indices) == 1:
            return Prediction.from_files(
                sequence_path=self.file_settings.sequence_path,
                fragments_path=self.file_settings.predicted_fragment_path,
            )

        return pred_sequences.get_column("prediction").to_list()

    def predict_sequence(
        self, group_idx: int, alphabet: NucleotideAlphabet, raw_fragments: RawFragments
    ) -> Tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
        """
        Predict sequence for given MS1 group.

        Parameters
        ----------
        group_idx : int
            Index of given MS1 group.
        alphabet : NucleotideAlphabet
            Nucleotide alphabet.
        raw_fragments : RawFragments
            Raw fragments.

        Returns
        -------
        su_fragments : Polars.DataFrame
            Standard-unit fragments.
        pred_fragments : Polars.DataFrame
            Predicted fragments.
        pred_sequence : Polars.DataFrame
            Predicted sequence.

        """
        print(f"\n\n--- Group {group_idx} -----------------------\n")

        logger.disable("spectrseqtools.fragments")
        try:
            predictor = SequencePredictor(
                solver_params=self.solver_params,
                file_settings=self.file_settings,
                classifier=self.classifier,
                filter_params=self.filter_params,
                alphabet=alphabet,
                raw_fragments=raw_fragments,
                options=self.options,
            )
            prediction, su_fragments = predictor.predict()

            print("Predicted sequence =\t", prediction.sequence)
        except NotImplementedError:
            return None, None, None

        return (
            su_fragments.fragments,
            prediction.fragments.fragments,
            prediction.sequence.to_dataframe(nucleotide_alphabet=alphabet),
        )


class SequencePredictor:
    """Class to predict sequence and fragment."""

    def __init__(
        self,
        solver_params: SolverParameters,
        file_settings: PredictionFileSettings,
        classifier: FragmentClassifier,
        filter_params: FilterParameters,
        alphabet: NucleotideAlphabet,
        raw_fragments: RawFragments,
        options: PredictionOptions,
    ):
        self.solver_params = solver_params
        self.file_settings = file_settings
        self.classifier = classifier
        self.filter_params = filter_params
        self.fragments = raw_fragments.ms2_fragments

        # Initialize intact mass
        with open(self.file_settings.meta_path, "r", encoding="utf-8") as f:
            meta = yaml.safe_load(f)

        ms1_infos = {}
        if "intact_mass" in meta.keys():
            ms1_infos["obs_mass"] = meta["intact_mass"]
        else:
            ms1_fragments = raw_fragments.ms1_fragments.fragments
            if ms1_fragments.height > 1:
                raise Exception("There is more than one MS1 mass in this dataframe")
            intact_fragment = ms1_fragments.row(named=True)
            ms1_infos["obs_mass"] = intact_fragment["observed_mass"]
            ms1_infos["ms1_mass_group"] = intact_fragment["ms1_mass_group"]
            ms1_infos["min_window_time"] = intact_fragment["min_window_time"]
            ms1_infos["max_window_time"] = intact_fragment["max_window_time"]
            ms1_infos["adduct_type"] = intact_fragment["adduct_type"]

        # Standardize intact sequence mass by removing START_END fragmentation to gain SU mass
        seq_mass_su = round(
            ms1_infos["obs_mass"] - self.classifier.start_end_fragmentation,
            classifier.error.decimal_places,
        )

        # Initialize SequenceInformation class
        seq_info = SequenceInformation(
            max_len=int(seq_mass_su / alphabet.min.nucleotide_mass),
            su_mass=seq_mass_su,
            modification_rate=options.modification_rate,
            max_variance=options.max_intact_mass_variance,
            **ms1_infos,
        )

        # Initialize CompositionInferrer class with traceback matrix
        matrix = TracebackMatrix.load_with_compression(
            alphabet=alphabet,
            compression_rate=int(options.compression_rate),
            max_seq_len=int(options.max_sequence_length),
        )
        inferrer = MatrixBasedInferrer(
            alphabet=alphabet,
            error=classifier.error,
            matrix=matrix,
            seq=seq_info,
        )
        self.inferrer = inferrer

        if "true_sequence" in meta:
            seq = Sequence.from_str(meta["true_sequence"]).sequence
            seq_weight = inferrer.alphabet.get_seq_weight(seq)
            print("True mass:\t\t", seq_weight)
            print("Measured mass (SU):\t", inferrer.seq.su_mass)
            print(
                "Within range (10ppm):\t",
                inferrer.is_valid_mass(
                    mass=abs(seq_weight - inferrer.seq.su_mass),
                    obs_masses=[inferrer.seq.obs_mass],
                ),
            )
            print()

        print("Alphabet after singleton reduction:")
        self.inferrer.print_alphabet()
        print()

        self.estimator = SequenceLengthEstimator.with_metric(
            metric=options.length_estimator_metric,
            inferrer=self.inferrer,
            solver_params=self.solver_params,
        )

    def predict(self) -> Tuple[Prediction, StandardUnitFragments]:
        """Predict sequence."""
        # TODO: Log to stderr instead of stdout
        fragments = self.fragments

        # Filter raw fragments
        fragments.filter_by_intensity(filter_params=self.filter_params)

        # Classify raw fragments into SU-fragments
        fragments = self.classifier.classify(fragments=fragments)

        # Filter SU-fragments
        fragments.filter_by_intact_mass(seq_info=self.inferrer.seq)
        fragments.filter_with_traceback_matrix(inferrer=self.inferrer)

        su_fragments = StandardUnitFragments(fragments=fragments.fragments)

        fragments.index()

        print("Number of fragments before prediction:\t\t\t", len(fragments))
        print()

        # Predict sequence
        prediction = self.predict_sequence(
            fragments=fragments,
            solver_params=self.solver_params,
        )

        return prediction, su_fragments

    def predict_sequence(
        self,
        fragments: StandardUnitFragments,
        solver_params: SolverParameters,
    ) -> Prediction:
        """
        Predict sequence from fragments (with all modifications).

        Parameters
        ----------
        fragments : StandardUnitFragments
            SU-fragments for prediction.
        solver_params : SolverParameters
            Solver parameter.

        Returns
        -------
        Prediction
            Predicted sequence and fragments.

        """
        fragments, compositions = self.filter_by_composition(fragments=fragments)

        skeleton_builder = SkeletonBuilder(
            compositions=compositions,
            inferrer=self.inferrer,
        )

        # Build skeleton sequence from both sides and align them into final sequence
        try:
            skeleton_seq, fragments = skeleton_builder.build_skeleton(
                fragments=fragments,
                estimator=self.estimator,
            )
        except Exception:
            return Prediction.default(meta=self.inferrer.seq)

        # Filter out terminal fragments that do not fit anywhere in skeleton
        print()
        print(
            f"Number of terminal fragments before filter:\t\t "
            f"{len(fragments.start)} + {len(fragments.end)}"
        )
        try:
            fragments.filter_with_linear_optimization(
                inferrer=self.inferrer,
                skeleton_seq=skeleton_seq,
                solver_params=solver_params,
                terminal_fragments_only=True,
            )
        except ValueError or IndexError:
            return Prediction.default(meta=self.inferrer.seq)
        print(
            f"Number of terminal fragments after filter:\t\t "
            f"{len(fragments.start)} + {len(fragments.end)}"
        )

        # Perform final class assignment
        print()
        print("Number of fragments before final class assignment:\t", len(fragments))
        try:
            fragments.finalize_class_assignment()
        except ValueError or IndexError:
            return Prediction.default(meta=self.inferrer.seq)
        print("Number of fragments after final class assignment:\t", len(fragments))

        print()
        print("Number of fragments before skeleton-based reduction:\t", len(fragments))

        # Reduce nucleotide alphabet based on skeleton
        fragments, mapping = self._reduce_alphabet(
            nucleotide_list=skeleton_seq.nucleotides, fragments=fragments
        )
        skeleton_seq.update_indexing(mapping=mapping)

        print("Number of fragments after skeleton-based reduction:\t", len(fragments))
        print()

        print("Alphabet after skeleton-based reduction:")
        self.inferrer.print_alphabet()
        print()

        # Filter out all internal fragments that do not fit anywhere in skeleton
        print(
            "Number of internal fragments before filter:\t\t", len(fragments.internal)
        )

        # TODO: Investigate LP initialization of highly modified sequences
        #  for being wrong-length predictions (min/max length issue?)
        try:
            fragments.filter_with_linear_optimization(
                inferrer=self.inferrer,
                skeleton_seq=skeleton_seq,
                solver_params=solver_params,
            )
        except ValueError or IndexError:
            return Prediction.default(meta=self.inferrer.seq)

        print("Number of internal fragments after filter:\t\t", len(fragments.internal))

        print()
        print("Number of fragments considered for fitting:\t\t", len(fragments))
        print()

        fragments.print_warning()

        # Remove ambiguities in skeleton by solving LP instance
        try:
            lp_instance = LinearProgramInstance(
                fragments=fragments.fragments,
                alphabet=self.inferrer.alphabet,
                seq=self.inferrer.seq,
                skeleton_seq=skeleton_seq,
            )

            return lp_instance.evaluate(solver_params=solver_params)
        except Exception:
            return Prediction.default(meta=self.inferrer.seq)

    def filter_by_composition(
        self, fragments: StandardUnitFragments
    ) -> Tuple[StandardUnitFragments, dict]:
        """
        Filter nucleotide alphabet and fragments by composition validity.

        Parameters
        ----------
        fragments : StandardUnitFragments
            SU-fragments before reduction.

        Returns
        -------
        StandardUnitFragments
            SU-fragments before reduction.
        dict
            Dictionary of masses and their corresponding compositions.

        """
        old_alphabet_size = -1

        singleton_compositions = fragments.collect_singleton_compositions(
            inferrer=self.inferrer
        )
        while old_alphabet_size != len(self.inferrer.alphabet):
            old_alphabet_size = len(self.inferrer.alphabet)

            max_weight = (
                self.inferrer.alphabet.max.nucleotide_mass
                * self.filter_params.nuc_weight_factor
            )

            # Roughly infer compositions for mass differences (to reduce the alphabet)
            # Note there may be faulty mass fragments leading to not truly existent values
            compositions = {
                **singleton_compositions,
                **fragments.start.collect_mass_difference_compositions(
                    inferrer=self.inferrer,
                    max_weight=max_weight,
                ),
                **fragments.end.collect_mass_difference_compositions(
                    inferrer=self.inferrer,
                    max_weight=max_weight,
                ),
            }

            # TODO: Also consider that the observations are not complete and that
            #  we probably don't see all the letters as diffs or singletons.
            #  Hence, maybe do the following: Solve first with the reduced
            #  alphabet, and if the optimization does not yield a sufficiently
            #  good result, then try again with an extended alphabet.

            # Reduce nucleotide alphabet based on fragments
            observed_nucleotides = {
                nuc for comp in compositions.values() for nuc in comp.nucleotides
            }
            fragments, _ = self._reduce_alphabet(
                nucleotide_list=observed_nucleotides, fragments=fragments
            )

        print("Alphabet after composition-based reduction:")
        self.inferrer.print_alphabet()
        print()

        return fragments, compositions

    def _reduce_alphabet(
        self, nucleotide_list: Set[int], fragments: StandardUnitFragments
    ) -> Tuple[StandardUnitFragments, dict]:
        """
        Reduce nucleotide alphabet (and fragments) by list of valid nucleotides.

        Parameters
        ----------
        nucleotide_list : Set[int]
            List of valid nucleotides.
        fragments : StandardUnitFragments
            SU-fragments before reduction.

        Returns
        -------
        fragments : StandardUnitFragments
            SU-fragments after reduction.
        mapping : dict
            Mapping between old and new indexing.

        """
        # Reduce nucleotide alphabet
        mapping = self.inferrer.reduce_alphabet(new_alphabet=nucleotide_list)

        # Filter out all fragments with no valid composition
        fragments.filter_with_traceback_matrix(inferrer=self.inferrer)

        return fragments, mapping


def select_solver(solver: SolverType) -> str:
    """Select solver."""
    match solver:
        case SolverType.CBC:
            return "PULP_CBC_CMD"
        case SolverType.GUROBI:
            return "GUROBI_CMD"
        case SolverType.HIGHS:
            return "HiGHS_CMD"
        case _:
            raise NotImplementedError(f"Support for '{solver}' is currently not given.")
