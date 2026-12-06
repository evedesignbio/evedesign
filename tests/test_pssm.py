"""
Tests for the position-specific scoring matrix (PSSM) restraint
"""
import pickle

import numpy as np
import pandas as pd
import pytest

from evedesign.constants import GAP, VALID_AA_SORTED
from evedesign.model import system_subset_model
from evedesign.restraints.pssm import PSSMRestraint
from evedesign.samplers.gibbs import GibbsSampler
from evedesign.sequence import Sequence, Sequences, sequence_weights
from evedesign.system import (
    DNA,
    EntityInstance,
    Ligand,
    Mutation,
    Protein,
    System,
    SystemInstance,
)

# alignment of four protein sequences over two columns:
# column 1: 3 x A, 1 x C; column 2: 3 x K, 1 x R
SIMPLE_MSA = ["AK", "AK", "AR", "CK"]


def _sequences(seqs, weights=None, aligned=True, format="a2m", type="protein"):  # noqa
    return Sequences(
        seqs=[Sequence(seq, id=f"seq{idx}") for idx, seq in enumerate(seqs)],
        aligned=aligned,
        format=format,
        type=type,
        weights=weights,
    )


def _simple_system(rep="AK", weights=None, first_index=1):
    return System([
        Protein(
            id="target",
            rep=rep,
            first_index=first_index,
            sequences=_sequences(SIMPLE_MSA, weights=weights),
        )
    ])


def _instance(*reps):
    return SystemInstance([EntityInstance(rep=rep) for rep in reps])


def _expected_score(count, total, pseudocount=1.0, num_symbols=20):
    """
    Reference implementation of the log-odds score of one symbol in one column
    for a uniform background over num_symbols symbols
    """
    background = 1.0 / num_symbols
    frequency = (count + pseudocount * background) / (total + pseudocount)

    return float(np.log(frequency / background))


# --- can_model / build -----------------------------------------------------------------


def test_can_model_accepts_alignment():
    ok, msg = PSSMRestraint.can_model(_simple_system())
    assert ok
    assert msg == ""


def test_can_model_rejects_system_without_alignment():
    system = System([Protein(id="target", rep="AK")])
    ok, msg = PSSMRestraint.can_model(system)
    assert not ok
    assert "alignment" in msg.lower()


def test_can_model_rejects_unaligned_sequences():
    system = System([
        Protein(
            id="target", rep="AK",
            sequences=_sequences(SIMPLE_MSA, aligned=False, format="fasta_unaligned"),
        )
    ])
    ok, msg = PSSMRestraint.can_model(system)
    assert not ok
    assert "aligned" in msg.lower()


def test_can_model_rejects_match_state_length_mismatch():
    system = System([
        Protein(id="target", rep="AKL", sequences=_sequences(SIMPLE_MSA)),
    ])
    ok, msg = PSSMRestraint.can_model(system)
    assert not ok
    assert "length" in msg.lower()


def test_can_model_rejects_entity_without_rep():
    system = System([Protein(id="target", sequences=_sequences(SIMPLE_MSA))])
    ok, msg = PSSMRestraint.can_model(system)
    assert not ok
    assert "rep" in msg.lower()


def test_can_model_rejects_empty_matrix_mapping():
    ok, msg = PSSMRestraint.can_model(_simple_system(), data={})
    assert not ok
    assert "at least one entity" in msg.lower()


def test_can_model_rejects_matrix_for_non_biopolymer():
    system = System([
        Protein(id="target", rep="AK", sequences=_sequences(SIMPLE_MSA)),
        Ligand(id="lig", rep="CCO", ligand_rep_type="smiles"),
    ])
    matrix = pd.DataFrame(0.0, index=[1], columns=VALID_AA_SORTED)
    ok, msg = PSSMRestraint.can_model(system, data={1: matrix})
    assert not ok
    assert "biopolymer" in msg.lower()


def test_can_model_rejects_matrix_with_invalid_positions():
    matrix = pd.DataFrame(0.0, index=[1, 7], columns=VALID_AA_SORTED)
    ok, msg = PSSMRestraint.can_model(_simple_system(), data={0: matrix})
    assert not ok
    assert "positions outside" in msg.lower()


def test_can_model_rejects_matrix_with_invalid_symbols():
    matrix = pd.DataFrame(0.0, index=[1], columns=["A", "B"])
    ok, msg = PSSMRestraint.can_model(_simple_system(), data={0: matrix})
    assert not ok
    assert "alphabet" in msg.lower()


def test_can_model_rejects_non_finite_matrix():
    matrix = pd.DataFrame(0.0, index=[1], columns=VALID_AA_SORTED)
    matrix.loc[1, "A"] = np.inf
    ok, msg = PSSMRestraint.can_model(_simple_system(), data={0: matrix})
    assert not ok
    assert "finite" in msg.lower()


def test_build_raises_on_invalid_system():
    system = System([Protein(id="target", rep="AK")])
    with pytest.raises(ValueError):
        PSSMRestraint().build(system)


def test_scoring_before_build_raises():
    restraint = PSSMRestraint()
    assert not restraint.ready
    with pytest.raises(ValueError):
        restraint.score([_instance("AK")])


def test_invalid_constructor_arguments():
    with pytest.raises(ValueError):
        PSSMRestraint(pseudocount=-1.0)

    with pytest.raises(ValueError):
        PSSMRestraint(max_gap_fraction=0.0)

    with pytest.raises(ValueError):
        PSSMRestraint(max_gap_fraction=1.5)

    with pytest.raises(ValueError):
        PSSMRestraint(theta=0.0)

    with pytest.raises(ValueError):
        PSSMRestraint(background="blosum")


# --- matrix estimation -----------------------------------------------------------------


def test_matrix_matches_reference_log_odds():
    restraint = PSSMRestraint(pseudocount=1.0).build(_simple_system())
    matrix = restraint.matrix()

    assert list(matrix.index) == [1, 2]
    assert list(matrix.columns) == VALID_AA_SORTED

    # column 1: 3/4 A, 1/4 C; column 2: 3/4 K, 1/4 R
    assert matrix.loc[1, "A"] == pytest.approx(_expected_score(3, 4))
    assert matrix.loc[1, "C"] == pytest.approx(_expected_score(1, 4))
    assert matrix.loc[1, "D"] == pytest.approx(_expected_score(0, 4))
    assert matrix.loc[2, "K"] == pytest.approx(_expected_score(3, 4))
    assert matrix.loc[2, "R"] == pytest.approx(_expected_score(1, 4))


def test_matrix_honors_first_index():
    restraint = PSSMRestraint().build(_simple_system(first_index=100))
    assert list(restraint.matrix().index) == [100, 101]


def test_matrix_for_unrestrained_entity_raises():
    restraint = PSSMRestraint().build(_simple_system())
    with pytest.raises(ValueError):
        restraint.matrix(entity=1)


def test_pseudocount_pulls_scores_towards_background():
    strong = PSSMRestraint(pseudocount=0.01).build(_simple_system()).matrix()
    weak = PSSMRestraint(pseudocount=10000.0).build(_simple_system()).matrix()

    assert strong.loc[1, "A"] > weak.loc[1, "A"]
    assert abs(weak.loc[1, "A"]) < 0.05
    # unobserved symbols are penalized less with a larger pseudocount
    assert strong.loc[1, "D"] < weak.loc[1, "D"]


def test_zero_pseudocount_gives_minus_inf_for_unobserved_symbols():
    matrix = PSSMRestraint(pseudocount=0.0).build(_simple_system()).matrix()
    assert np.isneginf(matrix.loc[1, "D"])
    assert matrix.loc[1, "A"] == pytest.approx(np.log(0.75 * 20))


def test_background_from_msa():
    # DNA alignment where every symbol of the alphabet is observed:
    # column 1 is 3 x A, 1 x C, overall frequencies are A 1/2, C 1/4, G 1/8, T 1/8
    system = System([
        DNA(
            id="target", rep="AC",
            sequences=_sequences(["AC", "AG", "AT", "CA"], type="dna"),
        )
    ])
    matrix = PSSMRestraint(pseudocount=0.0, background="msa").build(system).matrix()

    assert matrix.loc[1, "A"] == pytest.approx(np.log(0.75 / 0.5))
    assert matrix.loc[1, "C"] == pytest.approx(np.log(0.25 / 0.25))
    assert matrix.loc[1, "G"] == pytest.approx(-np.inf)


def test_background_from_msa_rejects_unobserved_symbols():
    # with a non-zero pseudocount the (unobserved) symbols would need a non-zero background
    restraint = PSSMRestraint(pseudocount=1.0, background="msa")
    with pytest.raises(ValueError, match="zero"):
        restraint.build(_simple_system())


def test_explicit_background():
    background = {symbol: 1.0 for symbol in VALID_AA_SORTED}
    # twice the frequency of all other symbols, and unnormalized on purpose
    background["A"] = 2.0

    restraint = PSSMRestraint(pseudocount=0.0, background=background).build(_simple_system())
    matrix = restraint.matrix()

    assert matrix.loc[1, "A"] == pytest.approx(np.log(0.75 / (2.0 / 21.0)))
    assert matrix.loc[1, "C"] == pytest.approx(np.log(0.25 / (1.0 / 21.0)))


def test_explicit_background_requires_full_alphabet():
    restraint = PSSMRestraint(background={"A": 1.0, "C": 1.0})
    with pytest.raises(ValueError, match="positive frequency"):
        restraint.build(_simple_system())


def test_unknown_symbols_in_alignment_are_not_counted():
    # X is not part of the protein alphabet and must be ignored in the column counts
    system = System([
        Protein(id="target", rep="AK", sequences=_sequences(["AK", "AK", "AR", "XK"])),
    ])
    matrix = PSSMRestraint(pseudocount=1.0).build(system).matrix()

    # column 1 only has three countable symbols left (3 x A)
    assert matrix.loc[1, "A"] == pytest.approx(_expected_score(3, 3))
    # column 2 is unaffected
    assert matrix.loc[2, "K"] == pytest.approx(_expected_score(3, 4))


def test_match_states_from_a3m_insertions():
    """
    Insert states (lowercase symbols and periods) are not part of the profile columns
    """
    sequences = Sequences(
        seqs=[
            Sequence("AK", id="query"),
            Sequence("AkK", id="hit1"),
            Sequence("A.K", id="hit2"),
            Sequence("CK", id="hit3"),
        ],
        aligned=True,
        format="a3m",
    )
    system = System([Protein(id="target", rep="AK", sequences=sequences)])
    restraint = PSSMRestraint(pseudocount=1.0).build(system)

    assert restraint.num_effective_sequences() == pytest.approx(4.0)
    assert restraint.matrix().loc[1, "A"] == pytest.approx(_expected_score(3, 4))
    assert restraint.matrix().loc[2, "K"] == pytest.approx(_expected_score(4, 4))


def test_scales_to_larger_alignments():
    """
    Profile estimation and scoring must work on alignment sizes that are realistic
    for a protein family rather than only on toy examples
    """
    rng = np.random.default_rng(0)
    length, num_seqs = 60, 500

    consensus = "".join(rng.choice(VALID_AA_SORTED, length))
    # homologs carry random mutations in 20% of all positions
    msa = [consensus]
    for _ in range(num_seqs - 1):
        seq = np.array(list(consensus))
        mutated = rng.random(length) < 0.2
        seq[mutated] = rng.choice(VALID_AA_SORTED, mutated.sum())
        msa.append("".join(seq))

    system = System([
        Protein(id="target", rep=consensus, sequences=_sequences(msa)),
    ])
    restraint = PSSMRestraint(pseudocount=1.0).build(system)

    shuffled = "".join(rng.permutation(list(consensus)))
    scores = restraint.score([_instance(consensus), _instance(shuffled)])

    # the consensus sequence must score far better than a shuffled version of itself
    assert scores[0].score > scores[1].score
    assert restraint.matrix().shape == (length, len(VALID_AA_SORTED))
    assert restraint.information_content().notna().all()


def test_precomputed_weights_are_honored():
    # down-weight the two identical sequences to a total weight of 1
    weights = [0.5, 0.5, 1.0, 1.0]
    restraint = PSSMRestraint(pseudocount=1.0).build(_simple_system(weights=weights))

    assert restraint.num_effective_sequences() == pytest.approx(3.0)
    assert restraint.matrix().loc[1, "A"] == pytest.approx(
        _expected_score(2.0, 3.0)
    )


def test_theta_reweighting_downweights_redundant_sequences():
    unweighted = PSSMRestraint(pseudocount=1.0).build(_simple_system())
    reweighted = PSSMRestraint(pseudocount=1.0, theta=0.9).build(_simple_system())

    assert unweighted.num_effective_sequences() == pytest.approx(4.0)
    # the two identical sequences form one cluster and contribute 0.5 each
    assert reweighted.num_effective_sequences() == pytest.approx(3.0)
    assert reweighted.matrix().loc[1, "A"] < unweighted.matrix().loc[1, "A"]


def test_weights_length_mismatch_raises():
    restraint = PSSMRestraint()
    with pytest.raises(ValueError, match="weights"):
        restraint.build(_simple_system(weights=[1.0, 1.0]))


def test_information_content():
    restraint = PSSMRestraint(pseudocount=1.0).build(_simple_system())
    info = restraint.information_content()

    assert list(info.index) == [1, 2]
    # both columns have the same (3, 1) symbol distribution
    assert info.loc[1] == pytest.approx(info.loc[2])
    assert 0 < info.loc[1] < np.log2(20)

    # a completely uninformative column carries no information
    flat = System([
        Protein(
            id="target", rep="A",
            sequences=_sequences(VALID_AA_SORTED),
        )
    ])
    flat_info = PSSMRestraint(pseudocount=1.0).build(flat).information_content()
    assert flat_info.loc[1] == pytest.approx(0.0, abs=1e-12)


def test_information_content_unavailable_for_supplied_matrix():
    matrix = pd.DataFrame(0.0, index=[1, 2], columns=VALID_AA_SORTED)
    restraint = PSSMRestraint().build(_simple_system(), data={0: matrix})

    assert restraint.num_effective_sequences() is None
    with pytest.raises(ValueError, match="alignment"):
        restraint.information_content()


# --- gap handling ----------------------------------------------------------------------


def test_max_gap_fraction_excludes_columns():
    system = System([
        Protein(
            id="target", rep="AK",
            sequences=_sequences(["AK", "A-", "A-", "A-"]),
        )
    ])
    restraint = PSSMRestraint(pseudocount=1.0, max_gap_fraction=0.5).build(system)
    matrix = restraint.matrix()

    assert not matrix.loc[1].isna().any()
    # column 2 is 75% gaps and therefore excluded
    assert matrix.loc[2].isna().all()
    assert np.isnan(restraint.information_content().loc[2])

    # excluded columns contribute a neutral score
    assert restraint.score([_instance("AK")])[0].score == pytest.approx(
        matrix.loc[1, "A"]
    )


def test_gaps_excluded_from_counts_by_default():
    system = System([
        Protein(
            id="target", rep="AK",
            sequences=_sequences(["AK", "AK", "AK", "-K"]),
        )
    ])
    restraint = PSSMRestraint(pseudocount=1.0).build(system)

    assert not restraint.handles_deletions
    assert GAP not in restraint.matrix().columns
    # frequencies are conditioned on the position being present (3 of 3 non-gap)
    assert restraint.matrix().loc[1, "A"] == pytest.approx(_expected_score(3, 3))


def test_include_gap_scores_deletions():
    system = System([
        Protein(
            id="target", rep="AK", deletions=True,
            sequences=_sequences(["AK", "AK", "AK", "-K"]),
        )
    ])
    restraint = PSSMRestraint(pseudocount=1.0, include_gap=True).build(system)

    assert restraint.handles_deletions
    matrix = restraint.matrix()
    assert GAP in matrix.columns
    assert matrix.loc[1, "A"] == pytest.approx(_expected_score(3, 4, num_symbols=21))
    assert matrix.loc[1, GAP] == pytest.approx(_expected_score(1, 4, num_symbols=21))

    # an instance carrying a deletion can be scored
    scored = restraint.score([_instance("-K")])
    assert scored[0].score == pytest.approx(matrix.loc[1, GAP] + matrix.loc[2, "K"])


def test_deletions_rejected_without_include_gap():
    restraint = PSSMRestraint().build(_simple_system())
    with pytest.raises(ValueError):
        restraint.score([_instance("-K")])


# --- score() ---------------------------------------------------------------------------


def test_score_sums_positions_and_does_not_mutate_input():
    restraint = PSSMRestraint(pseudocount=1.0).build(_simple_system())
    matrix = restraint.matrix()

    instances = [_instance("AK"), _instance("CR"), _instance("WW")]
    scored = restraint.score(instances)

    assert [instance.score for instance in instances] == [None, None, None]
    assert scored[0].score == pytest.approx(matrix.loc[1, "A"] + matrix.loc[2, "K"])
    assert scored[1].score == pytest.approx(matrix.loc[1, "C"] + matrix.loc[2, "R"])
    assert scored[2].score == pytest.approx(matrix.loc[1, "W"] + matrix.loc[2, "W"])
    assert scored[0].score > scored[1].score > scored[2].score


def test_score_empty_instance_list():
    restraint = PSSMRestraint().build(_simple_system())
    assert restraint.score([]) == []


def test_score_adds_up_across_entities_and_skips_unrestrained():
    system = System([
        Protein(id="first", rep="AK", sequences=_sequences(SIMPLE_MSA)),
        Protein(id="second", rep="AK", sequences=_sequences(["AK", "AK", "AR", "CK"])),
        # no alignment: not restrained, must contribute a neutral score
        Protein(id="third", rep="WW"),
    ])
    restraint = PSSMRestraint(pseudocount=1.0).build(system)
    matrix = restraint.matrix(entity=0)

    scored = restraint.score([_instance("AK", "AK", "WW")])
    assert scored[0].score == pytest.approx(
        2 * (matrix.loc[1, "A"] + matrix.loc[2, "K"])
    )

    # changing the unrestrained entity does not change the score
    other = restraint.score([_instance("AK", "AK", "AA")])
    assert other[0].score == pytest.approx(scored[0].score)


def test_score_matches_conditional_scores():
    restraint = PSSMRestraint(pseudocount=1.0).build(_simple_system())
    instance = _instance("CR")

    # positions are scored independently, so the full score is the sum of the
    # conditional scores of the symbols the instance actually carries
    conditional = restraint.score_conditional(
        [instance, instance], [0, 0], [1, 2]
    )
    expected = conditional.loc[(0, 0, 1), "C"] + conditional.loc[(1, 0, 2), "R"]

    assert restraint.score([instance])[0].score == pytest.approx(expected)


def test_score_rejects_instance_of_wrong_length():
    restraint = PSSMRestraint().build(_simple_system())
    with pytest.raises(ValueError):
        restraint.score([_instance("AKL")])


# --- mutation scoring ------------------------------------------------------------------


def test_score_mutants_matches_full_rescoring():
    restraint = PSSMRestraint(pseudocount=1.0).build(_simple_system())
    instance = _instance("AK")

    mutants = [
        [Mutation(entity=0, pos=1, ref="A", to="C")],
        [Mutation(entity=0, pos=2, ref="K", to="R")],
        [
            Mutation(entity=0, pos=1, ref="A", to="C"),
            Mutation(entity=0, pos=2, ref="K", to="R"),
        ],
        [Mutation(entity=0, pos=1, ref="A", to="A")],
    ]

    scored = restraint.score_mutants(instance, mutants)
    assert ["".join(inst[0].rep) for inst in scored] == ["CK", "AR", "CR", "AK"]

    reference = restraint.score([instance])[0].score
    expected = [
        restraint.score([_instance(rep)])[0].score - reference
        for rep in ["CK", "AR", "CR", "AK"]
    ]

    assert [inst.score for inst in scored] == pytest.approx(expected)
    # self-substitutions are neutral
    assert scored[3].score == pytest.approx(0.0)


def test_score_mutants_rejects_invalid_mutant():
    restraint = PSSMRestraint().build(_simple_system())
    with pytest.raises(ValueError):
        restraint.score_mutants(
            _instance("AK"), [[Mutation(entity=0, pos=1, ref="C", to="W")]]
        )


def test_score_mutants_rejects_repeated_position():
    restraint = PSSMRestraint().build(_simple_system())
    mutant = [
        Mutation(entity=0, pos=1, ref="A", to="C"),
        Mutation(entity=0, pos=1, ref="A", to="W"),
    ]
    with pytest.raises(ValueError, match="same"):
        restraint.score_mutants(_instance("AK"), [mutant])


def test_single_mutation_scan():
    restraint = PSSMRestraint(pseudocount=1.0).build(_simple_system())
    matrix = restraint.matrix()

    scan = restraint.single_mutation_scan(_instance("AK"))

    assert list(scan.columns) == VALID_AA_SORTED
    assert list(scan.index) == [(0, 1, "A"), (0, 2, "K")]

    # scores are relative to the symbol of the instance
    assert scan.loc[(0, 1, "A"), "A"] == pytest.approx(0.0)
    assert scan.loc[(0, 1, "A"), "C"] == pytest.approx(
        matrix.loc[1, "C"] - matrix.loc[1, "A"]
    )
    assert scan.loc[(0, 2, "K"), "R"] == pytest.approx(
        matrix.loc[2, "R"] - matrix.loc[2, "K"]
    )


def test_single_mutation_scan_position_subset():
    restraint = PSSMRestraint().build(_simple_system())
    scan = restraint.single_mutation_scan(_instance("AK"), entity=0, positions=[2])
    assert list(scan.index) == [(0, 2, "K")]


# --- score_conditional() ---------------------------------------------------------------


def test_score_conditional_returns_matrix_rows():
    restraint = PSSMRestraint(pseudocount=1.0).build(_simple_system())
    matrix = restraint.matrix()

    scores = restraint.score_conditional(
        [_instance("AK"), _instance("CR")], [0, 0], [2, 1]
    )

    assert list(scores.index.names) == ["instance", "entity", "pos"]
    assert list(scores.index) == [(0, 0, 2), (1, 0, 1)]
    assert list(scores.columns) == VALID_AA_SORTED
    assert scores.loc[(0, 0, 2)].to_numpy() == pytest.approx(
        matrix.loc[2].to_numpy()
    )
    assert scores.loc[(1, 0, 1)].to_numpy() == pytest.approx(
        matrix.loc[1].to_numpy()
    )


def test_score_conditional_mixed_alphabets():
    system = System([
        Protein(id="prot", rep="AK", sequences=_sequences(SIMPLE_MSA)),
        DNA(
            id="dna", rep="AC",
            sequences=_sequences(["AC", "AC", "AG", "TC"], type="dna"),
        ),
    ])
    restraint = PSSMRestraint(pseudocount=1.0).build(system)

    scores = restraint.score_conditional(
        [_instance("AK", "AC")] * 2, [0, 1], [1, 1]
    )

    # the merged alphabet spans both entity types (the DNA bases happen to also be
    # amino acid one-letter codes here), symbols outside the alphabet of the entity
    # of a row are NaN
    assert set(scores.columns) == set(VALID_AA_SORTED)
    assert not scores.loc[(0, 0, 1), VALID_AA_SORTED].isna().any()

    dna_row = scores.loc[(1, 1, 1)]
    assert set(dna_row.dropna().index) == {"A", "C", "G", "T"}
    assert dna_row["A"] == pytest.approx(
        _expected_score(3, 4, num_symbols=4)
    )
    assert dna_row["T"] == pytest.approx(
        _expected_score(1, 4, num_symbols=4)
    )


def test_score_conditional_neutral_for_unrestrained_entity():
    system = System([
        Protein(id="prot", rep="AK", sequences=_sequences(SIMPLE_MSA)),
        Protein(id="other", rep="WW"),
    ])
    restraint = PSSMRestraint().build(system)

    scores = restraint.score_conditional([_instance("AK", "WW")], [1], [1])
    assert (scores.loc[(0, 1, 1)] == 0.0).all()


def test_score_conditional_rejects_invalid_position():
    restraint = PSSMRestraint().build(_simple_system())
    with pytest.raises(ValueError, match="Invalid positions"):
        restraint.score_conditional([_instance("AK")], [0], [3])


def test_score_conditional_rejects_length_mismatch():
    restraint = PSSMRestraint().build(_simple_system())
    with pytest.raises(ValueError):
        restraint.score_conditional([_instance("AK")], [0, 0], [1, 2])


def test_score_conditional_rejects_non_biopolymer_entity():
    system = System([
        Protein(id="target", rep="AK", sequences=_sequences(SIMPLE_MSA)),
        Ligand(id="lig", rep="CCO", ligand_rep_type="smiles"),
    ])
    restraint = PSSMRestraint().build(system)
    instance = SystemInstance([EntityInstance(rep="AK"), EntityInstance()])

    with pytest.raises(ValueError, match="biopolymer"):
        restraint.score_conditional([instance], [1], [1])


# --- user-supplied matrices ------------------------------------------------------------


def test_supplied_matrix_restrains_subset_of_positions():
    # position weight matrix of a two-base motif, supplied for a longer DNA entity
    system = System([DNA(id="promoter", rep="ACGT")])
    motif = pd.DataFrame(
        [
            {"A": 2.0, "C": -1.0, "G": -1.0, "T": -1.0},
            {"A": -1.0, "C": 2.0, "G": -1.0, "T": -1.0},
        ],
        index=[2, 3],
    )

    restraint = PSSMRestraint().build(system, data={0: motif})

    matrix = restraint.matrix()
    assert matrix.loc[1].isna().all()
    assert matrix.loc[2, "A"] == 2.0

    # only the two motif positions contribute (A at position 2, C at position 3)
    assert restraint.score([_instance("AACT")])[0].score == pytest.approx(4.0)
    assert restraint.score([_instance("TACT")])[0].score == pytest.approx(4.0)
    assert restraint.score([_instance("AAGT")])[0].score == pytest.approx(1.0)

    # substitutions outside the motif are neutral
    scan = restraint.single_mutation_scan(_instance("AACT"))
    assert (scan.loc[(0, 1, "A")].dropna() == 0.0).all()
    assert scan.loc[(0, 2, "A"), "C"] == pytest.approx(-3.0)


def test_supplied_matrix_requires_full_symbol_set():
    system = System([DNA(id="promoter", rep="ACGT")])
    motif = pd.DataFrame([{"A": 1.0, "C": 1.0, "G": 1.0}], index=[1])

    with pytest.raises(ValueError, match="one column per symbol"):
        PSSMRestraint().build(system, data={0: motif})


def test_supplied_matrix_ignores_alignments():
    matrix = pd.DataFrame(
        [{symbol: 0.0 for symbol in VALID_AA_SORTED}], index=[1]
    )
    restraint = PSSMRestraint().build(_simple_system(), data={0: matrix})

    assert restraint.score([_instance("AK")])[0].score == pytest.approx(0.0)


# --- integration -----------------------------------------------------------------------


def test_gibbs_sampling_recovers_profile_consensus():
    """
    Low-temperature Gibbs sampling against the restraint must reconstruct the
    consensus sequence of the alignment the profile was built from
    """
    consensus = "ACDEFG"
    msa = [consensus] * 5 + [
        "WCDEFG", "AWDEFG", "ACWEFG", "ACDWFG", "ACDEWG", "ACDEFW",
    ]

    system = System([
        Protein(
            id="target", rep="WWWWWW", first_index=10,
            sequences=_sequences(msa),
        )
    ])
    restraint = PSSMRestraint(pseudocount=1.0).build(system)

    sampler = GibbsSampler([restraint], weights=[1.0], num_sweeps=3, rng=np.random.default_rng(0))
    designs = sampler.generate(num_designs=2, temperature=1e-6)

    for design in designs:
        assert "".join(design[0].rep) == consensus


def test_system_subset_model_wrapper():
    """
    The restraint must keep working when wrapped to operate on a subset of entities
    """
    system = System([
        Protein(id="context", rep="WWWW"),
        Protein(id="target", rep="AK", sequences=_sequences(SIMPLE_MSA)),
    ])

    subset_class = system_subset_model(PSSMRestraint)
    restraint = subset_class(pseudocount=1.0).build(system, None, entity_subset=[1])

    full = PSSMRestraint(pseudocount=1.0).build(_simple_system())
    instance = _instance("WWWW", "AK")

    assert restraint.score([instance])[0].score == pytest.approx(
        full.score([_instance("AK")])[0].score
    )

    scores = restraint.score_conditional([instance], [1], [1])
    assert list(scores.index) == [(0, 1, 1)]
    assert scores.loc[(0, 1, 1), "A"] == pytest.approx(full.matrix().loc[1, "A"])


def test_restraint_survives_pickling():
    restraint = PSSMRestraint(pseudocount=1.0).build(_simple_system())
    restored = pickle.loads(pickle.dumps(restraint))

    assert restored.ready
    pd.testing.assert_frame_equal(restored.matrix(), restraint.matrix())
    assert restored.score([_instance("AK")])[0].score == pytest.approx(
        restraint.score([_instance("AK")])[0].score
    )


# --- sequence_weights helper -----------------------------------------------------------


def test_sequence_weights_downweights_redundancy():
    weights = sequence_weights(["AAAA", "AAAA", "CCCC"], theta=0.9)
    assert weights == pytest.approx([0.5, 0.5, 1.0])


def test_sequence_weights_matches_compute_weights():
    sequences = Sequences(
        seqs=[Sequence(seq, id=str(idx)) for idx, seq in enumerate(SIMPLE_MSA)],
        aligned=True,
        format="a3m",
    )
    assert sequences.compute_weights(theta=0.9).weights == pytest.approx(
        sequence_weights(SIMPLE_MSA, theta=0.9)
    )


def test_sequence_weights_validates_input():
    with pytest.raises(ValueError, match="at least one"):
        sequence_weights([])

    with pytest.raises(ValueError, match="same length"):
        sequence_weights(["AAAA", "AAA"])
