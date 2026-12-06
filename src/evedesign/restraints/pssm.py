"""
Restraining designed sequences to a position-specific scoring matrix (PSSM)

A PSSM (aka sequence profile) summarizes an entire multiple sequence alignment of homologs
into one log-odds matrix of positions x symbols, which makes it a very cheap stand-in for an
evolutionary objective: scoring a design is a single table lookup per position, and the score of
any substitution is exact and independent of the rest of the sequence. This makes the restraint
particularly useful as a component of multiobjective design runs (e.g. keeping Gibbs sampling
inside the sequence space of a protein family while optimizing expensive models on top),
or to condition nucleotide designs on an experimentally determined binding motif
(position weight matrix) supplied by the user.

Note on sign convention:
Scoring methods return log-odds of observing the design under the profile relative to the
background distribution, i.e. a *positive* weight on this restraint during sampling enforces
designs that agree with the profile, a negative weight designs that disagree with it.
"""
from collections import defaultdict
from typing import Literal, Mapping, Self, Sequence

import numpy as np
import pandas as pd

from evedesign.constants import GAP
from evedesign.model import (
    BaseModel,
    ConditionalMutationScorer,
    MutationScorer,
    Scorer,
    assign_scores_to_instances,
)
from evedesign.sequence import sequence_weights
from evedesign.system import BiopolymerEntity, Entity, Mutant, System, SystemInstance
from evedesign.types import StatusCallback
from evedesign.utils import map_array, status_done, status_start, str_to_np_char_view

"""
User-supplied position-specific scoring matrices, mapping from entity index to a dataframe
of positions (index, in entity numbering i.e. starting at Entity.first_index) x
symbols (columns). Values are interpreted as log-odds scores that are summed across positions.
"""
EntityToMatrix = Mapping[int, pd.DataFrame]

"""
Background distribution used to turn alignment frequencies into log-odds scores: either
uniform over the alphabet, the overall (weighted) symbol frequencies of the alignment itself,
or an explicit mapping from symbol to frequency.
"""
BackgroundSpec = Literal["uniform", "msa"] | Mapping[str, float]


class PSSMRestraint(BaseModel, Scorer, MutationScorer, ConditionalMutationScorer):
    """
    Position-specific scoring matrix (sequence profile) restraint

    The matrix for each entity is either estimated from the multiple sequence alignment
    attached to that entity (Entity.sequences), or supplied directly by the user via the
    data parameter of build() (e.g. a position weight matrix of a transcription factor
    binding site, or a profile computed by an external tool).

    For MSA-derived matrices, the score of symbol a at position i is

        s(i, a) = log( f(i, a) / q(a) )

    where f(i, a) are the (optionally reweighted) alignment frequencies regularized with
    a Dirichlet prior centered on the background distribution q,

        f(i, a) = ( c(i, a) + pseudocount * q(a) ) / ( sum_b c(i, b) + pseudocount )

    and c(i, a) are the weighted symbol counts in alignment column i. Scores of a design are
    the sum of s(i, a) across all restrained positions and entities, i.e. the log-odds of the
    design under the profile (natural log, in nats).

    Positions and entities the restraint does not cover contribute a neutral score of 0 rather
    than being removed from positions(), so that adding this restraint to a multiobjective
    design run never shrinks the set of designable positions. This applies to entities without
    a matrix, to positions outside a user-supplied matrix, and to alignment columns excluded
    by max_gap_fraction.
    """
    available = True
    name: str = "PSSMRestraint"
    citations: list[str] = [
        # profile analysis (Gribskov, McLachlan & Eisenberg 1987)
        "doi:10.1073/pnas.84.13.4355",
        # position-specific score matrices as used in PSI-BLAST (Altschul et al. 1997)
        "doi:10.1093/nar/25.17.3389",
    ]

    requires_gpu: bool = False
    supports_gpu: bool = False
    supports_gpu_parallel: bool = False
    supports_cpu_parallel: bool = False

    # the matrix columns are defined relative to the entity representation
    requires_target: bool = True
    requires_fixed_length: bool = True
    handles_insertions: bool = False

    required_entity_attributes: list[str] | None = []
    # an alignment is required unless matrices are supplied explicitly to build()
    optional_entity_attributes: list[str] | None = ["sequences"]

    def __init__(
        self,
        pseudocount: float = 1.0,
        background: BackgroundSpec = "uniform",
        include_gap: bool = False,
        max_gap_fraction: float = 1.0,
        theta: float | None = None,
        reweighting_method: Literal["theta_nogaps", "theta_withgaps"] = "theta_nogaps",
        cpu: int | None = None,
    ):
        """
        Create new PSSM restraint

        Parameters
        ----------
        pseudocount
            Total prior mass (in units of effective sequences) distributed across symbols
            according to the background distribution before computing frequencies. Larger
            values pull poorly covered columns towards a neutral score of 0; 0 disables
            regularization (not recommended, as unobserved symbols then score -inf).
        background
            Background distribution the profile is scored against: "uniform" over the
            alphabet, "msa" for the overall (weighted) symbol frequencies of the alignment,
            or an explicit mapping from symbol to frequency (will be normalized, and must
            assign non-zero frequency to every symbol of the alphabet).
            Only applies to matrices estimated from an alignment.
        include_gap
            If True, treat the gap symbol as a regular symbol of the alphabet: gaps are
            counted in the alignment columns and deletions can be scored (and sampled)
            like any other substitution. If False (default), gaps are excluded from the
            column counts, i.e. frequencies are conditioned on the position being present,
            and the restraint does not handle deletions.
        max_gap_fraction
            Alignment columns whose (unweighted) gap frequency exceeds this threshold are
            excluded from the restraint and contribute a neutral score of 0. Defaults to 1.0,
            i.e. all columns are used. Only applies to matrices estimated from an alignment.
        theta
            Sequence identity threshold for reweighting the alignment to correct for
            phylogenetic redundancy (sequences with pairwise identity >= theta are clustered
            and down-weighted). Only used for entities whose Sequences carry no precomputed
            weights; if None, such alignments are used unweighted.
        reweighting_method
            Whether to exclude ("theta_nogaps") or include ("theta_withgaps") gaps in the
            pairwise identity calculation used for reweighting
        cpu
            Number of threads to use for sequence reweighting (None uses all available)
        """
        if pseudocount < 0:
            raise ValueError("pseudocount must be >= 0")

        if not 0.0 < max_gap_fraction <= 1.0:
            raise ValueError("max_gap_fraction must be in (0, 1]")

        if theta is not None and not 0.0 < theta <= 1.0:
            raise ValueError("theta must be in (0, 1]")

        if isinstance(background, str) and background not in ("uniform", "msa"):
            raise ValueError(
                f"Invalid background: {background} (must be 'uniform', 'msa' or a mapping)"
            )

        self.pseudocount = pseudocount
        self.background = background
        self.include_gap = include_gap
        self.max_gap_fraction = max_gap_fraction
        self.theta = theta
        self.reweighting_method = reweighting_method
        self.cpu = cpu

        self._system: System | None = None

        # per entity: symbol order of the matrix columns (= scorable alphabet of the entity)
        self._symbols: dict[int, list[str]] | None = None
        # per entity: matrix of positions x symbols with log-odds scores (0 where not restrained)
        self._scores: dict[int, np.ndarray] | None = None
        # per entity: boolean mask of positions covered by the restraint
        self._restrained: dict[int, np.ndarray] | None = None
        # per entity: regularized alignment frequencies (None for user-supplied matrices)
        self._frequencies: dict[int, np.ndarray | None] | None = None
        # per entity: background distribution (None for user-supplied matrices)
        self._backgrounds: dict[int, np.ndarray | None] | None = None
        # per entity: number of effective sequences in the alignment (None for user-supplied)
        self._num_eff: dict[int, float | None] | None = None

    # --- core properties -------------------------------------------------------------------

    @property
    def handles_deletions(self) -> bool:
        # gaps are only a scorable symbol if they are part of the profile
        return self.include_gap

    @property
    def system(self) -> System | None:
        return self._system

    @property
    def ready(self) -> bool:
        return self._system is not None and self._scores is not None

    # --- alignment handling ----------------------------------------------------------------

    @staticmethod
    def _match_state_seqs(entity: BiopolymerEntity) -> list[str]:
        """
        Extract the match states (i.e. the alignment columns relative to the entity
        representation) of the alignment attached to an entity

        Works for any aligned format where insertions are coded by lowercase symbols
        and/or periods (a3m, a2m, aligned fasta).
        """
        return [seq.remove_insertions().seq for seq in entity.sequences.seqs]

    @classmethod
    def _alignment_entities(cls, system: System) -> list[int]:
        """
        Entity indices of all biopolymer entities in system carrying an alignment
        """
        return [
            entity_idx for entity_idx, entity in system.biopolymers()
            if entity.sequences is not None and len(entity.sequences.seqs) > 0
        ]

    # --- model building --------------------------------------------------------------------

    @classmethod
    def can_model(
        cls,
        system: System,
        data: EntityToMatrix | None = None,
    ) -> tuple[bool, str]:
        if data is None:
            entity_indices = cls._alignment_entities(system)

            if len(entity_indices) == 0:
                return False, (
                    "Must either provide an alignment (entity.sequences) on at least one "
                    "biopolymer entity, or supply precomputed matrices to build()"
                )
        else:
            if len(data) == 0:
                return False, "Must specify at least one entity with a scoring matrix"

            entity_indices = list(data.keys())

        for entity_idx in entity_indices:
            if not 0 <= entity_idx < len(system):
                return False, f"Invalid entity index: {entity_idx}"

            entity = system[entity_idx]
            if not isinstance(entity, BiopolymerEntity):
                return False, f"Entity {entity_idx} is not a biopolymer entity"

            if not entity.defined_sequence():
                return False, f"Entity {entity_idx} must have a defined rep sequence"

            length = len(entity.rep)

            if data is None:
                if not entity.sequences.aligned:
                    return False, f"Alignment on entity {entity_idx} must be aligned"

                match_lengths = {
                    len(seq) for seq in cls._match_state_seqs(entity)
                }
                if match_lengths != {length}:
                    return False, (
                        f"Alignment on entity {entity_idx} has match state length(s) "
                        f"{sorted(match_lengths)} but entity representation has length {length}"
                    )
            else:
                matrix = data[entity_idx]
                if not isinstance(matrix, pd.DataFrame):
                    return False, f"Matrix for entity {entity_idx} must be a pandas DataFrame"

                if len(matrix) == 0 or len(matrix.columns) == 0:
                    return False, f"Matrix for entity {entity_idx} must not be empty"

                invalid_pos = sorted(
                    set(matrix.index) - set(entity.positions())
                )
                if len(invalid_pos) > 0:
                    return False, (
                        f"Matrix for entity {entity_idx} contains positions outside the entity "
                        f"({entity.first_index} to {entity.first_index + length - 1}): {invalid_pos}"
                    )

                if matrix.index.has_duplicates:
                    return False, f"Matrix for entity {entity_idx} has duplicate positions"

                invalid_symbols = sorted(
                    set(matrix.columns) - set(entity.alphabet(include_gap=True))
                )
                if len(invalid_symbols) > 0:
                    return False, (
                        f"Matrix for entity {entity_idx} contains symbols outside the entity "
                        f"alphabet: {invalid_symbols}"
                    )

                if not np.isfinite(matrix.to_numpy(dtype=float)).all():
                    return False, (
                        f"Matrix for entity {entity_idx} must only contain finite values"
                    )

        return True, ""

    def _background_frequencies(
        self,
        symbols: Sequence[str],
        counts: np.ndarray,
    ) -> np.ndarray:
        """
        Determine the background distribution to score the profile against

        Parameters
        ----------
        symbols
            Symbol order of the alphabet
        counts
            Weighted symbol counts of the alignment (positions x symbols), used
            for the "msa" background

        Returns
        -------
        Background frequencies in the order of symbols
        """
        if self.background == "uniform":
            return np.full(len(symbols), 1.0 / len(symbols))

        if self.background == "msa":
            total = counts.sum(axis=0)
            if total.sum() <= 0:
                raise ValueError(
                    "Cannot derive background frequencies from alignment without any "
                    "countable symbols"
                )

            background = total / total.sum()
            if (background <= 0).any():
                missing = [
                    symbol for symbol, freq in zip(symbols, background) if freq <= 0
                ]
                raise ValueError(
                    "Background frequencies estimated from the alignment are zero for "
                    f"symbol(s) {missing}; use background='uniform' or supply explicit "
                    "frequencies instead"
                )

            return background

        # explicit mapping from symbol to frequency
        missing = [symbol for symbol in symbols if self.background.get(symbol, 0.0) <= 0]
        if len(missing) > 0:
            raise ValueError(
                f"Background must assign a positive frequency to every symbol of the "
                f"alphabet, but is missing or non-positive for {missing}"
            )

        background = np.array(
            [float(self.background[symbol]) for symbol in symbols]
        )

        return background / background.sum()

    def _matrix_from_alignment(
        self,
        entity_idx: int,
        entity: BiopolymerEntity,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """
        Estimate a PSSM from the alignment attached to an entity

        Returns
        -------
        scores
            Log-odds scores (positions x symbols), 0 for excluded columns
        frequencies
            Regularized alignment frequencies (positions x symbols)
        background
            Background frequencies used for the log-odds (symbols)
        restrained
            Boolean mask of columns included in the restraint (positions)
        num_eff
            Number of effective sequences in the alignment
        """
        symbols = self._symbols[entity_idx]
        match_seqs = self._match_state_seqs(entity)

        # map alignment to columns of the matrix, with all symbols outside the alphabet
        # (ambiguous residues, masks, ...) mapped to a dedicated bucket that is not counted
        symbol_to_col = defaultdict(
            lambda: len(symbols),
            {symbol: idx for idx, symbol in enumerate(symbols)}
        )

        char_matrix = str_to_np_char_view(match_seqs)
        matrix = map_array(char_matrix, symbol_to_col)

        weights = entity.sequences.weights
        if weights is None and self.theta is not None:
            weights = sequence_weights(
                match_seqs,
                type=entity.type,
                theta=self.theta,
                method=self.reweighting_method,
                cpu=self.cpu,
            )

        if weights is None:
            weights_arr = np.ones(len(match_seqs))
        else:
            if len(weights) != len(match_seqs):
                raise ValueError(
                    f"Number of sequence weights ({len(weights)}) on entity {entity_idx} does "
                    f"not match number of sequences in alignment ({len(match_seqs)})"
                )

            weights_arr = np.asarray(weights, dtype=float)
            if (weights_arr < 0).any():
                raise ValueError(
                    f"Sequence weights on entity {entity_idx} must not be negative"
                )

        num_eff = float(weights_arr.sum())
        if num_eff <= 0:
            raise ValueError(
                f"Sequence weights on entity {entity_idx} must not sum to zero"
            )

        # weighted symbol counts per alignment column, dropping the bucket of unknown symbols
        num_pos = len(entity.rep)
        counts = np.zeros((num_pos, len(symbols)))
        for pos_idx in range(num_pos):
            counts[pos_idx, :] = np.bincount(
                matrix[:, pos_idx], weights=weights_arr, minlength=len(symbols) + 1
            )[:len(symbols)]

        # unweighted gap frequency per column determines which columns to keep
        gap_fraction = np.asarray(char_matrix == GAP).mean(axis=0)
        restrained = gap_fraction <= self.max_gap_fraction

        background = self._background_frequencies(symbols, counts)

        # regularize with a Dirichlet prior centered on the background distribution
        totals = counts.sum(axis=1, keepdims=True)
        frequencies = (
            (counts + self.pseudocount * background[None, :]) / (totals + self.pseudocount)
        )

        with np.errstate(divide="ignore"):
            scores = np.log(frequencies / background[None, :])

        # neutral score for excluded columns
        scores[~restrained, :] = 0.0

        return scores, frequencies, background, restrained, num_eff

    def _matrix_from_dataframe(
        self,
        entity_idx: int,
        entity: BiopolymerEntity,
        matrix: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Convert a user-supplied scoring matrix into the internal representation

        Returns
        -------
        scores
            Log-odds scores (positions x symbols), 0 for positions not covered by the matrix
        restrained
            Boolean mask of positions covered by the matrix
        """
        symbols = self._symbols[entity_idx]

        if set(matrix.columns) != set(symbols):
            raise ValueError(
                f"Matrix for entity {entity_idx} must have exactly one column per symbol of "
                f"the scorable alphabet {symbols} (got {sorted(matrix.columns)}; note that the "
                f"gap symbol is only scorable with include_gap=True)"
            )

        scores = np.zeros((len(entity.rep), len(symbols)))
        restrained = np.zeros(len(entity.rep), dtype=bool)

        pos_idx = np.asarray(matrix.index, dtype=int) - entity.first_index
        scores[pos_idx, :] = matrix[symbols].to_numpy(dtype=float)
        restrained[pos_idx] = True

        return scores, restrained

    def build(
        self,
        system: System,
        data: EntityToMatrix | None = None,
        status_callback: StatusCallback | None = None,
    ) -> Self:
        """
        Build the restraint, either from the alignments attached to the system entities
        (data is None) or from explicitly supplied scoring matrices

        Parameters
        ----------
        system
            Molecular system to be modelled
        data
            Optional mapping from entity index to a dataframe of positions (index, in entity
            numbering) x symbols (columns) holding log-odds scores. If given, matrices are
            taken exclusively from this mapping and any alignments on the system are ignored.
        status_callback
            Callback function to track computation status

        Returns
        -------
        self
        """
        self.can_model_or_raise(system, data)

        status_start(status_callback, "Building PSSM restraint")

        self._system = system

        self._symbols = {}
        self._scores = {}
        self._restrained = {}
        self._frequencies = {}
        self._backgrounds = {}
        self._num_eff = {}

        if data is None:
            entity_indices = self._alignment_entities(system)
        else:
            entity_indices = list(data.keys())

        for entity_idx in entity_indices:
            entity = system.biopolymer(entity_idx)
            self._symbols[entity_idx] = entity.alphabet(
                include_gap=self.include_gap, include_inserts=False
            )

            if data is None:
                (
                    scores, frequencies, background, restrained, num_eff
                ) = self._matrix_from_alignment(entity_idx, entity)

                self._frequencies[entity_idx] = frequencies
                self._backgrounds[entity_idx] = background
                self._num_eff[entity_idx] = num_eff
            else:
                scores, restrained = self._matrix_from_dataframe(
                    entity_idx, entity, data[entity_idx]
                )

                self._frequencies[entity_idx] = None
                self._backgrounds[entity_idx] = None
                self._num_eff[entity_idx] = None

            self._scores[entity_idx] = scores
            self._restrained[entity_idx] = restrained

        status_done(status_callback, "PSSM restraint ready")

        return self

    # --- inspection ------------------------------------------------------------------------

    def matrix(self, entity: int = 0) -> pd.DataFrame:
        """
        Return the scoring matrix of an entity for inspection (e.g. plotting a sequence logo
        or checking which positions are restrained)

        Parameters
        ----------
        entity
            Index of entity in system

        Returns
        -------
        Dataframe of positions (in entity numbering) x symbols holding log-odds scores;
        positions not covered by the restraint contain NaN
        """
        self.ready_or_raise()

        if entity not in self._scores:
            raise ValueError(
                f"Entity {entity} is not restrained, available entities "
                f"are {sorted(self._scores)}"
            )

        scores = self._scores[entity].copy()
        scores[~self._restrained[entity], :] = np.nan

        return pd.DataFrame(
            scores,
            index=pd.Index(self.system.biopolymer(entity).positions(), name="pos"),
            columns=self._symbols[entity],
        )

    def information_content(self, entity: int = 0) -> pd.Series:
        """
        Return the information content (relative entropy to the background distribution,
        in bits) of each alignment column, i.e. how strongly the profile constrains each
        position

        Only available for matrices estimated from an alignment.

        Parameters
        ----------
        entity
            Index of entity in system

        Returns
        -------
        Series of per-position information content (in bits), indexed by position in entity
        numbering; positions not covered by the restraint contain NaN
        """
        self.ready_or_raise()

        if entity not in self._scores:
            raise ValueError(
                f"Entity {entity} is not restrained, available entities "
                f"are {sorted(self._scores)}"
            )

        frequencies = self._frequencies[entity]
        if frequencies is None:
            raise ValueError(
                f"Information content is only available for matrices estimated from an "
                f"alignment, but entity {entity} uses a user-supplied matrix"
            )

        background = self._backgrounds[entity]
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = frequencies * np.log2(frequencies / background[None, :])

        # symbols with zero frequency do not contribute (0 * log 0 == 0)
        relative_entropy = np.where(frequencies > 0, terms, 0.0).sum(axis=1)

        relative_entropy[~self._restrained[entity]] = np.nan

        return pd.Series(
            relative_entropy,
            index=pd.Index(self.system.biopolymer(entity).positions(), name="pos"),
            name="information_content",
        )

    def num_effective_sequences(self, entity: int = 0) -> float | None:
        """
        Return the number of effective sequences (sum of sequence weights) of the alignment
        the matrix of an entity was estimated from, or None for user-supplied matrices

        Parameters
        ----------
        entity
            Index of entity in system

        Returns
        -------
        Number of effective sequences, or None
        """
        self.ready_or_raise()

        if entity not in self._scores:
            raise ValueError(
                f"Entity {entity} is not restrained, available entities "
                f"are {sorted(self._scores)}"
            )

        return self._num_eff[entity]

    # --- scoring ---------------------------------------------------------------------------

    def _symbol_score(self, entity: int, pos: int, symbol: str) -> float:
        """
        Look up the score of a single symbol at one entity position (0 if not restrained)
        """
        if entity not in self._scores:
            return 0.0

        symbols = self._symbols[entity]
        if symbol not in symbols:
            # symbol outside the scorable alphabet (e.g. gap with include_gap=False);
            # cannot occur in validated instances/mutants, treated as neutral for safety
            return 0.0

        pos_idx = pos - self.system.biopolymer(entity).first_index

        return float(self._scores[entity][pos_idx, symbols.index(symbol)])

    def score(
        self,
        instances: Sequence[SystemInstance],
        status_callback: StatusCallback | None = None,
    ) -> list[SystemInstance]:
        self.ready_or_raise()
        self._validate_instances(instances)

        if len(instances) == 0:
            return []

        status_start(status_callback, "Scoring sequences against PSSM")

        scores = np.zeros(len(instances))

        for entity_idx, entity_scores in self._scores.items():
            num_pos, num_symbols = entity_scores.shape

            # all symbols outside the scorable alphabet contribute a neutral score
            symbol_to_col = defaultdict(
                lambda: num_symbols,
                {symbol: idx for idx, symbol in enumerate(self._symbols[entity_idx])}
            )

            lookup = np.hstack([
                entity_scores, np.zeros((num_pos, 1))
            ])

            # extract sequences for current entity from all instances as one array
            # (do not use np.array(list) as this is way slower)
            reps = np.array([
                instance[entity_idx].rep for instance in instances
            ])

            cols = map_array(reps, symbol_to_col)

            scores += lookup[
                np.arange(num_pos)[None, :], cols
            ].sum(axis=1)

        status_done(status_callback, "Scoring complete")

        return assign_scores_to_instances(instances, scores)

    def score_mutants(
        self,
        instance: SystemInstance,
        mutants: Sequence[Mutant],
        status_callback: StatusCallback | None = None,
    ) -> list[SystemInstance]:
        """
        Compute the exact score difference of each mutant relative to the given instance

        Since the profile scores positions independently, the score difference of a mutant is
        the sum of the per-position differences of its mutations, which does not require
        rescoring the full sequences.
        """
        self.ready_or_raise()
        self._validate_instances([instance])

        self.system.valid_mutants(
            instance,
            mutants,
            deletions=self.handles_deletions,
            insertions=self.handles_insertions,
            raise_invalid=True,
        )

        status_start(status_callback, "Scoring mutants against PSSM")

        deltas = np.zeros(len(mutants))

        for mutant_idx, mutant in enumerate(mutants):
            mutated_positions = {
                (mutation.entity, mutation.pos) for mutation in mutant
            }
            if len(mutated_positions) != len(mutant):
                raise ValueError(
                    f"Mutant {mutant_idx} contains more than one mutation at the same "
                    f"position, which does not define a unique score difference"
                )

            deltas[mutant_idx] = sum(
                self._symbol_score(mutation.entity, mutation.pos, mutation.to)
                - self._symbol_score(mutation.entity, mutation.pos, mutation.ref)
                for mutation in mutant
            )

        status_done(status_callback, "Mutant scoring complete")

        return assign_scores_to_instances(
            self.system.mutate(instance, mutants), deltas
        )

    def score_conditional(
        self,
        instances: Sequence[SystemInstance],
        entities: Sequence[int],
        positions: Sequence[int],
        status_callback: StatusCallback | None = None,
    ) -> pd.DataFrame:
        """
        Compute the scores of all substitutions at one position per instance

        Since the profile scores positions independently, these conditional scores do not
        depend on the rest of the sequence and are a direct lookup in the scoring matrix.
        """
        self.ready_or_raise()

        if not len(instances) == len(entities) == len(positions):
            raise ValueError(
                "Sequences for instances, entities and positions must all have same length"
            )

        self._validate_instances(instances)

        status_start(status_callback, "Computing conditional PSSM scores")

        entities_arr = np.asarray(entities, dtype=int)
        positions_arr = np.asarray(positions, dtype=int)

        for entity_idx in set(entities):
            if not 0 <= entity_idx < len(self.system) or not isinstance(
                self.system[entity_idx], BiopolymerEntity
            ):
                raise ValueError(f"Entity {entity_idx} is not a biopolymer entity")

        merged_alphabet = Entity.merge_alphabet_symbols([
            self.system.biopolymer(entity_idx).alphabet(
                include_gap=self.handles_deletions,
                include_inserts=self.handles_insertions,
            ) for entity_idx in set(entities)
        ])

        merged_col = {
            symbol: idx for idx, symbol in enumerate(merged_alphabet)
        }

        # symbols that are not part of the alphabet of the entity of a given row stay NaN
        values = np.full((len(instances), len(merged_alphabet)), np.nan)

        for entity_idx in sorted(set(entities)):
            entity = self.system.biopolymer(entity_idx)
            rows = np.flatnonzero(entities_arr == entity_idx)

            # validate positions without materializing all available positions per instance
            pos_idx = positions_arr[rows] - entity.first_index
            if ((pos_idx < 0) | (pos_idx >= len(entity.rep))).any():
                invalid = sorted(set(positions_arr[rows][
                    (pos_idx < 0) | (pos_idx >= len(entity.rep))
                ].tolist()))
                raise ValueError(
                    f"Invalid positions for entity {entity_idx}: {invalid} (valid positions "
                    f"are {entity.first_index} to {entity.first_index + len(entity.rep) - 1})"
                )

            symbols = entity.alphabet(
                include_gap=self.handles_deletions, include_inserts=self.handles_insertions
            )
            cols = [merged_col[symbol] for symbol in symbols]

            if entity_idx in self._scores:
                assert self._symbols[entity_idx] == symbols, "Mismatch of symbol order"
                values[np.ix_(rows, cols)] = self._scores[entity_idx][pos_idx, :]
            else:
                # entity is not restrained, all substitutions are neutral
                values[np.ix_(rows, cols)] = 0.0

        status_done(status_callback, "Conditional scoring complete")

        return pd.DataFrame(
            values,
            columns=merged_alphabet,
            index=pd.MultiIndex.from_arrays(
                [np.arange(len(instances)), entities_arr, positions_arr],
                names=["instance", "entity", "pos"],
            ),
        )
