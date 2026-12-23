import json
from pathlib import Path

import numpy as np
import pytest
import yaml
import biotite.structure as struc
from biotite.structure.io.pdbx import CIFFile, set_structure

from evedesign.models.boltz.convert import (
    _write_a3m, _write_csv, system_instance_to_yaml, prediction_to_instance,
)
from evedesign.types import SCORE_COMPONENT_KEY
from evedesign.sequence import Sequence, Sequences
from evedesign.system import Entity, EntityInstance, System, SystemInstance, Protein

# convert.py imports pyyaml, which only ships in the boltz2fold extras
pytestmark = pytest.mark.boltz2fold


def _read_a3m(path: Path) -> list[tuple[str, str]]:
    """Return [(header, seq), ...] from an A3M file (query first, then hits)."""
    records = []
    header = None
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"):
                header = line[1:]
            elif header is not None:
                records.append((header, line))
                header = None
    return records


def _entity_with_msa(rep: str, hits: list[Sequence]) -> Entity:
    return Protein(
        rep=rep,
        id="query",
        first_index=1,
        sequences=Sequences(seqs=hits, aligned=True, format="a3m"),
    )


def test_write_a3m_old_query_none_writes_verbatim(tmp_path):
    # Back-compat: no old_query -> hits written exactly as stored
    entity = _entity_with_msa("ALCD", [Sequence("ALSD", id="seq1"), Sequence("ALCE", id="seq2")])
    instance = EntityInstance(rep="VICD")
    out = _write_a3m(entity, instance, tmp_path / "msa" / "A.a3m", old_query=None)

    records = _read_a3m(out)
    assert records[0] == ("query", "VICD")          # query line is the instance rep
    assert [r[1] for r in records[1:]] == ["ALSD", "ALCE"]  # hits unchanged


def test_write_a3m_old_query_equals_instance_no_remap(tmp_path):
    # old_query == instance rep -> remap skipped, hits verbatim
    entity = _entity_with_msa("ALCD", [Sequence("ALSD", id="seq1"), Sequence("ALCE", id="seq2")])
    instance = EntityInstance(rep="ALCD")
    out = _write_a3m(entity, instance, tmp_path / "msa" / "A.a3m", old_query=entity.rep)

    records = _read_a3m(out)
    assert records[0] == ("query", "ALCD")
    assert [r[1] for r in records[1:]] == ["ALSD", "ALCE"]


def test_write_a3m_remap_applied_on_deletion(tmp_path):
    # old_query differs (deletion at column 1) -> hits remapped, column dropped
    entity = _entity_with_msa("ALCD", [Sequence("ALSD", id="seq1"), Sequence("ALCE", id="seq2")])
    instance = EntityInstance(rep="V-CD")
    out = _write_a3m(entity, instance, tmp_path / "msa" / "A.a3m", old_query=entity.rep)

    records = _read_a3m(out)
    # query line is the normalized designed sequence: gap stripped
    assert records[0] == ("query", "VCD")
    # hits remapped: column 1 removed from each
    assert [r[1] for r in records[1:]] == ["ASD", "ACE"]


def test_write_a3m_remap_applied_on_insertion(tmp_path):
    # insertion (lowercase 't') -> gap column added to each hit
    entity = _entity_with_msa("ALCD", [Sequence("ALSD", id="seq1"), Sequence("ALCE", id="seq2")])
    instance = EntityInstance(rep="VICtD")
    out = _write_a3m(entity, instance, tmp_path / "msa" / "A.a3m", old_query=entity.rep)

    records = _read_a3m(out)
    # query line normalized: lowercase insertion uppercased
    assert records[0] == ("query", "VICTD")
    assert [r[1] for r in records[1:]] == ["ALS-D", "ALC-E"]


def test_msa_file_is_written_per_instance(tmp_path):
    # All YAMLs of a batch are written before Boltz-2 reads any of them, so each
    # instance's MSA must still hold its own query once all are on disk.
    entity = _entity_with_msa("ALCD", [Sequence("ALSD", id="seq1"), Sequence("ALCE", id="seq2")])
    system = System([entity])

    entries = []
    for i, rep in enumerate(["VICD", "MLCD"]):
        yaml_path = tmp_path / f"instance_{i}.yaml"
        system_instance_to_yaml(
            system, SystemInstance([EntityInstance(rep=rep)]), yaml_path
        )
        entries.append(yaml.safe_load(yaml_path.read_text())["sequences"][0]["protein"])

    assert entries[0]["msa"] != entries[1]["msa"]
    for entry in entries:
        assert _read_a3m(Path(entry["msa"]))[0][1] == entry["sequence"]


def test_write_csv_real_mmseqs_pair_keys(tmp_path):
    # Query occupies key=0; paired hits are numbered from 1 by first appearance
    # so they never collide with the query row in Boltz-2's construct_paired_msa
    # (matching Boltz's own compute_msa output).
    hits = [
        Sequence("MAST", id="p0", key="pair-0"),
        Sequence("VAST", id="p1", key="pair-1"),
        Sequence("GAST", id="u0", key=None),      # unpaired
    ]
    entity = _entity_with_msa("MAST", hits)
    instance = EntityInstance(rep="MAST")
    out = _write_csv(entity, instance, tmp_path / "msa" / "A.csv")

    rows = out.read_text().splitlines()
    assert rows == [
        "key,sequence",
        "0,MAST",      # query first
        "1,MAST",      # hit p0: pair-0 -> taxid 1
        "2,VAST",      # hit p1: pair-1 -> taxid 2
        "-1,GAST",     # unpaired -> -1
    ]


def test_write_csv_is_key_format_agnostic(tmp_path):
    # Arbitrary (non-"pair-") key values: two sequences from the same organism
    # share a key -> same taxonomy_id; a different organism -> different id;
    # key=None -> -1. The consumer never inspects the key's format.
    hits = [
        Sequence("MAST", id="a1", key="orgA"),
        Sequence("VAST", id="a2", key="orgA"),   # same key as a1 -> same taxid
        Sequence("GAST", id="b1", key="orgB"),   # different key -> different taxid
        Sequence("KAST", id="u0", key=None),     # unpaired
    ]
    entity = _entity_with_msa("MAST", hits)
    instance = EntityInstance(rep="MAST")
    out = _write_csv(entity, instance, tmp_path / "msa" / "A.csv")

    rows = out.read_text().splitlines()
    assert rows[0] == "key,sequence"
    assert rows[1] == "0,MAST"                   # query first
    a1_tax, a1_seq = rows[2].split(",")
    a2_tax, _ = rows[3].split(",")
    b1_tax, _ = rows[4].split(",")
    assert a1_tax == a2_tax                       # shared key -> shared taxid
    assert b1_tax != a1_tax                        # distinct key -> distinct taxid
    assert rows[5] == "-1,KAST"                   # unpaired -> -1
    # taxonomy_ids are stable 1-based integers by first appearance (0 reserved for query)
    assert {a1_tax, b1_tax} == {"1", "2"}


def test_write_csv_remaps_and_preserves_pairing(tmp_path):
    hits = [
        Sequence("MAST", id="p0", key="org"),
        Sequence("VAST", id="p1", key="org"),
        Sequence("GKST", id="u", key=None),
    ]
    entity = _entity_with_msa("MAST", hits)
    instance = EntityInstance(rep="M-ST")
    out = _write_csv(entity, instance, tmp_path / "msa" / "A.csv", old_query=entity.rep)

    rows = out.read_text().splitlines()
    assert rows == [
        "key,sequence",
        "0,MST",
        "1,MST",
        "1,VST",
        "-1,GST",
    ]


def test_write_csv_shared_taxids_across_chains_with_staggered_keys(tmp_path):
    # Multi-chain system with query-leading paired MSAs (as produced by
    # add_sequences_mmseqs2) where chain B is missing an intermediate pair key:
    # shared key_to_taxid keeps matching keys aligned across chains, and
    # 1-based taxids prevent the first non-query hit from colliding with key=0.
    entity_a = Protein(
        rep="MAST",
        id="A",
        first_index=1,
        sequences=Sequences(
            seqs=[
                Sequence("MAST", id="q", key="pair-0"),
                Sequence("VAST", id="p1", key="pair-1"),
                Sequence("GAST", id="p2", key="pair-2"),
            ],
            aligned=True,
            format="a3m",
            query="MAST",
        ),
    )
    entity_b = Protein(
        rep="KLMN",
        id="B",
        first_index=1,
        sequences=Sequences(
            seqs=[
                Sequence("KLMN", id="q", key="pair-0"),
                Sequence("RLMN", id="p2", key="pair-2"),  # pair-1 absent in chain B
            ],
            aligned=True,
            format="a3m",
            query="KLMN",
        ),
    )
    system = System([entity_a, entity_b])
    yaml_path = tmp_path / "complex.yaml"
    system_instance_to_yaml(
        system,
        SystemInstance([EntityInstance(rep="MAST"), EntityInstance(rep="KLMN")]),
        yaml_path,
    )
    entries = yaml.safe_load(yaml_path.read_text())["sequences"]
    rows_a = Path(entries[0]["protein"]["msa"]).read_text().splitlines()
    rows_b = Path(entries[1]["protein"]["msa"]).read_text().splitlines()

    assert rows_a == [
        "key,sequence",
        "0,MAST",
        "1,VAST",
        "2,GAST",
    ]
    assert rows_b == [
        "key,sequence",
        "0,KLMN",
        "2,RLMN",
    ]


# 3. Boltz-2 output -> SystemInstance (prediction_to_instance)


def _write_prediction(record_dir: Path, rep: str, metrics: dict[str, float]) -> None:
    """
    Minimal stand-in for what BoltzWriter leaves behind for one record:
    one CA-only mmCIF chain numbered from 1, plus its confidence JSON.
    """
    record_dir.mkdir(parents=True, exist_ok=True)

    n = len(rep)
    atoms = struc.AtomArray(n)
    atoms.coord = np.arange(n * 3, dtype=np.float32).reshape(n, 3)
    atoms.chain_id = np.array(["A"] * n)
    atoms.res_id = np.arange(1, n + 1)
    atoms.res_name = np.array(["ALA"] * n)
    atoms.atom_name = np.array(["CA"] * n)
    atoms.element = np.array(["C"] * n)

    cif = CIFFile()
    set_structure(cif, atoms)
    cif.write(record_dir / "model_0.cif")

    (record_dir / "confidence_model_0.json").write_text(json.dumps(metrics))


@pytest.fixture
def prediction(tmp_path):
    """A one-entity system and a prediction directory holding its folded output."""
    rep = "MAST"
    system = System([Protein(rep=rep, id="query", first_index=1)])
    predictions_dir = tmp_path / "predictions"
    _write_prediction(
        predictions_dir / "instance_0", rep,
        {"confidence_score": 0.8, "complex_plddt": 0.9},
    )
    return system, predictions_dir


def _convert(system, predictions_dir, instance):
    return prediction_to_instance(
        record_id="instance_0",
        predictions_dir=predictions_dir,
        system=system,
        instance=instance,
        chain_to_entity={"A": 0},
    )


def test_prediction_keeps_the_instance_id(prediction):
    """The folded instance is the same design, so it carries the id it came in with."""
    system, predictions_dir = prediction
    instance = system.rep_to_instance()
    instance.id = "design-7"

    result = _convert(system, predictions_dir, instance)

    assert result.id == "design-7"
    assert result[0].models is not None


def test_prediction_keeps_metadata_written_by_other_models(prediction):
    """Keys other models wrote survive, and their score components are not dropped."""
    system, predictions_dir = prediction
    instance = system.rep_to_instance()
    other_score = {
        "index": 0, "name": "MolecularWeight", "weight": 1.0,
        "score": 1.5, "ref_score": None,
    }
    instance.metadata = {
        SCORE_COMPONENT_KEY: [other_score],
        "sites": [{"entity": 0, "pos": 1, "length": 1, "type": "t_cell_epitope",
                   "subtype": "allele", "score": None, "weight": None}],
    }

    result = _convert(system, predictions_dir, instance)

    assert result.metadata["sites"] == instance.metadata["sites"]
    scores = result.metadata[SCORE_COMPONENT_KEY]
    assert other_score in scores
    assert {entry["name"] for entry in scores} == {
        "MolecularWeight", "confidence_score", "complex_plddt",
    }
    # the input instance is left as it was, metadata included
    assert instance.metadata[SCORE_COMPONENT_KEY] == [other_score]


def test_prediction_replaces_only_its_own_score_entries(prediction):
    """Folding the same instance twice updates its own entries instead of duplicating them."""
    system, predictions_dir = prediction
    instance = system.rep_to_instance()

    once = _convert(system, predictions_dir, instance)
    twice = _convert(system, predictions_dir, once)

    assert twice.metadata[SCORE_COMPONENT_KEY] == once.metadata[SCORE_COMPONENT_KEY]
