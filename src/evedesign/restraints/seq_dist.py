"""
Restraining generated sequence distance to reference sequences
"""
from typing import Self, Sequence

import numpy as np

from evedesign.model import BaseModel, Scorer, ConditionalMutationScorer, MutationScorer, assign_scores_to_instances
from evedesign.system import Entity, System, SystemInstance
from evedesign.types import StatusCallback
from evedesign.utils import str_to_np_char_view, map_array

EntityToReferenceSeqs = dict[int, list[str]]


class LinearSeqDistRestraint(BaseModel, Scorer, MutationScorer, ConditionalMutationScorer):
    """
    Linear distance restraint between generated sequences and a set of reference sequences.
    For simplicity, assumes all compared sequences (i.e. on a per-entity basis) have the same
    length and are aligned.

    # TODO: not yet optimized for performance (when using large sequence sets, bring in numba)
    # TODO: constructor param for number of CPUs to use (when parallelizing)?

    Note on sign convention:
    Scoring methods return distance (or delta of distance) to reference sequences; i.e. a positive
    weight on this restraint during sampling will enforce sequences to become more dissimilar
    to the reference sequence(s); a negative weight will enforce designs to become more similar.
    """
    available = True
    name: str = "LinearSeqDistRestraint"
    citations: list[str] = ["doi:10.1038/s41467-024-49119-x"]

    requires_gpu: bool = False
    supports_gpu: bool = False
    supports_gpu_parallel: bool = False
    supports_cpu_parallel: bool = False

    requires_target: bool = True
    requires_fixed_length: bool = True
    handles_deletions: bool = True
    handles_insertions: bool = False

    required_entity_attributes: list[str] | None = []
    optional_entity_attributes: list[str] | None = []

    def __init__(
        self,
        exclude_gaps_from_distance: bool = True,
    ):
        """
        Create new linear sequence distance restrain

        Parameters
        ----------
        exclude_gaps_from_distance
            If True, do not count positions where either of two compared sequences
            has a gap symbol
        """
        self._system = None

        # will hold mapped and verified reference sequences for comparison
        self._ref_seqs = None
        self._alphabets = None
        self._alphabet_mapping = None
        self._ref_seqs_mapped = None

        self.exclude_gaps_from_distance = exclude_gaps_from_distance

    @property
    def ready(self):
        return (
            self.system is not None and
            self._ref_seqs is not None and
            self._alphabets is not None and
            self._alphabet_mapping is not None and
            self._ref_seqs_mapped is not None
        )

    @property
    def system(self) -> System | None:
        return self._system

    @classmethod
    def can_model(
        cls,
        system: System,
        data: EntityToReferenceSeqs,
    ) -> tuple[bool, str]:
        # core requirements: we need at least one restrained biopolymer sequence,
        # and length of all sequences per entity must agree with reference sequence

        # determine valid sequence entities that could be restrained
        valid_entities_to_len = {
            entity_idx: len(entity.rep) for entity_idx, entity in system.biopolymers() if entity.defined_sequence()
        }

        if len(data) == 0:
            return False, "Must specify at least one entity with reference sequences"

        # iterate through all specified reference sequences on each of the entities and verify
        for entity_idx, ref_seqs in data.items():
            if entity_idx not in valid_entities_to_len:
                return False, (
                    f"Restraint specified on entity {entity_idx} but valid "
                    f"entities with defined representation are {list(valid_entities_to_len.keys())}"
                )

            if len(ref_seqs) == 0:
                return False, f"Must specify at least one reference sequence for entity {entity_idx}"

            cur_entity_length = valid_entities_to_len[entity_idx]
            invalid = [seq for seq in ref_seqs if len(seq) != cur_entity_length]
            if len(invalid) > 0:
                return False, f"Reference sequence(s) do not have correct length of {cur_entity_length}: {invalid}"

        return True, ""

    def build(
        self,
        system: System,
        data: EntityToReferenceSeqs,
        status_callback: StatusCallback | None = None,
    ) -> Self:
        # verify if we can model the system
        self.can_model_or_raise(system, data)

        # store system with this instance
        self._system = system

        # store reference sequences for comparison (already checked validity via can_model() above)
        self._ref_seqs = {
            entity_idx: str_to_np_char_view(
                entity_ref_seqs
            ) for entity_idx, entity_ref_seqs in data.items()
        }

        # store alphabets for each entity
        self._alphabets = {
            entity_idx: entity.alphabet(include_gap=True)
            for entity_idx, entity in self._system.biopolymers()
            if entity.defined_sequence()
        }

        # merge alphabet symbols across all constrained entities and create mapping to numerical indices
        merged_symbols = Entity.merge_alphabet_symbols([
            alphabet for entity_idx, alphabet in self._alphabets.items() if entity_idx in self._ref_seqs
        ])

        self._alphabet_mapping = {
            symbol: idx for idx, symbol in enumerate(merged_symbols)
        }

        # map to numerical indices
        try:
            self._ref_seqs_mapped = {
                entity_idx: map_array(
                    entity_ref_seqs, self._alphabet_mapping
                )
                for entity_idx, entity_ref_seqs in self._ref_seqs.items()
            }
        except KeyError as e:
            raise ValueError("Invalid symbol in reference sequences") from e

        return self

    def score(
        self,
        instances: Sequence[SystemInstance],
        status_callback: StatusCallback | None = None
    ) -> list[SystemInstance]:
        self.ready_or_raise()

        # validate instance sequences with specific requirements for this class
        self._validate_instances(instances)

        if len(instances) == 0:
            return []

        # for accumulating distances across all entities and instances
        dists = np.zeros(len(instances), dtype="int")

        # loop through target entities
        for entity_idx, cur_ref_seqs in self._ref_seqs.items():
            # extract sequences for current entity from instances as numpy array
            # (do not use np.array(list) as this is way slower)
            x = np.array(
                [inst[entity_idx].rep for inst in instances]
            )

            # iterate through references one by one;
            # TODO: optimize with numba or scipy cdist if large reference sequence sets
            #  (e.g. comparing to MSA) become relevant
            for ref in cur_ref_seqs:
                # silence type warnings by wrapping in array()
                diff = np.array(ref != x)

                if self.exclude_gaps_from_distance:
                    diff = diff & (ref != "-") & (x != "-")

                dists += diff.sum(axis=1)

        return assign_scores_to_instances(instances, dists)

