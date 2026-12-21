"""evedesign.remote.wrapping and wrapped models through the remote worker."""

import dill
import numpy as np
import pytest

from evedesign.restraints.physicochemical import MolecularWeightRestraint
from evedesign.remote.wrapping import apply_wraps

SUBSET = "evedesign.model:system_subset_model"
TAGGED = f"{__name__}:tagged"
MW = {"class": "evedesign.restraints.physicochemical:MolecularWeightRestraint",
      "args": {"lower_bound": 0, "upper_bound": 1e9}}


def tagged(cls, label: str = "x"):
    class Tagged(cls):
        pass

    Tagged.label = label
    return Tagged


@pytest.fixture
def complex_():
    from evedesign.system import Protein, System

    return System([Protein(rep="MKTAYIAKQR", id="A"), Protein(rep="GSHMLEDPVK", id="B")])


def test_apply_wraps(complex_):
    wrap = [SUBSET, {"factory": TAGGED, "args": {"label": "z"}}]
    cls = apply_wraps(MolecularWeightRestraint, wrap)
    assert cls.label == "z" and cls.__mro__[1].__name__ == "SubsetModel"      # first entry innermost
    assert apply_wraps(MolecularWeightRestraint, wrap) is cls                  # cached
    model = cls(lower_bound=0, upper_bound=1e9).build(complex_, None, entity_subset=[1])
    assert {e for e, _ in model.positions(None)} == {1}
    with pytest.raises(TypeError, match="tagged.*lable"):
        apply_wraps(MolecularWeightRestraint, [{"factory": TAGGED, "args": {"lable": "z"}}])


def test_remote_wrap_and_build_args(complex_, monkeypatch):
    import evedesign.remote.api as api
    from evedesign.remote import open_built, open_model

    from .test_local import LOCAL, InProcessTransport

    monkeypatch.setattr(api, "launch", lambda target, image: InProcessTransport())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    with open_model(LOCAL, {**MW, "wrap": [SUBSET]}) as m:
        m.build(complex_, None, entity_subset=[1])                             # keywords reach build()
        assert m.system is complex_ and {e for e, _ in m.positions(None)} == {1}

    nested = {**MW, "wrap": [SUBSET], "build_args": {"entity_subset": [1]}}   # per nested spec
    spec = {"class": "evedesign.samplers.gibbs:GibbsSampler", "args": {"num_sweeps": 1},
            "models": {"scorers": [nested, nested]}}
    with open_built(LOCAL, spec, complex_) as sampler:
        sampler.generate(num_designs=1)
        assert [r.get("wrap") for r in sampler.provenance["models"]][:2] == [[{"factory": SUBSET, "args": {}}]] * 2
        assert dill.loads(sampler.fetch_serialized()[0]).entity_subset == [1]


SUPERVISED = {
    "class": "evedesign.models.supervised:SklearnPredictorOnEmbeddingsScores",
    "args": {"predictor": "Ridge", "target_name": "y", "use_scores": False},
    "models": {"embedder": {"class": "evedesign.models.embedders:BLOSUMEmbedder"}},
}


def labeled(complex_, entity_subset=None):
    """Six instances of `complex_` differing in its second entity, cut to `entity_subset` if given."""
    from evedesign.dataset import LabeledInstanceDataset
    instances = []
    for i, aa in enumerate("GASTVL"):
        instance = complex_.rep_to_instance(require_reps=True).copy()
        rep = list(instance[1].rep)
        rep[i] = aa
        instance[1].rep = np.array(rep, dtype="U1")
        instances.append(instance if entity_subset is None else instance.subset_entities(entity_subset))
    return LabeledInstanceDataset(instances=instances, labels={"y": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]})


def test_entity_subset_scopes_nested_models_and_data(complex_):
    """A scoped model's nested models are built on its subset, and so is its training data."""
    from evedesign.models.embedders import BLOSUMEmbedder
    from evedesign.models.supervised import SklearnPredictorOnEmbeddingsScores
    from evedesign.remote.build import build_local

    subset = complex_.subset_entities([1])
    spec = {**SUPERVISED, "wrap": [SUBSET], "build_args": {"entity_subset": [1]}}
    data = labeled(complex_)                              # whole-system instances, as a caller has them
    instance = data.instances[0]

    model, _, records = build_local(spec, complex_, data)

    assert model.model.embedder.system == subset          # the child is built on the subset
    assert model.system == complex_                       # outward, the whole system
    assert {e for e, _ in model.positions(instance)} == {1}
    assert records[-1]["build_args"] == {"entity_subset": [1]}   # the scope is in provenance
    assert records[0]["build_args"] == {}                        # the embedder's own build took none

    # the same model trained on instances the caller filtered itself scores identically
    by_hand = SklearnPredictorOnEmbeddingsScores(
        **SUPERVISED["args"], embedder=BLOSUMEmbedder().build(subset, None),
    ).build(subset, labeled(complex_, [1]))
    assert model.score([instance])[0].score == pytest.approx(
        by_hand.score([instance.subset_entities([1])])[0].score)


def test_placed_child_of_a_scoped_model_is_opened_on_its_subset(complex_, monkeypatch):
    """A nested model opened on another target belongs to its parent's subset, not the whole system."""
    import evedesign.remote.api as api
    from evedesign.remote import build_local, open_built

    from .test_local import LOCAL, InProcessTransport

    monkeypatch.setattr(api, "launch", lambda target, image: InProcessTransport())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    spec = {**SUPERVISED, "wrap": [SUBSET], "build_args": {"entity_subset": [1]}}
    child = spec["models"]["embedder"]
    data = labeled(complex_)

    with open_built(LOCAL, child, complex_.subset_entities([1])) as proxy:
        model, _, _ = build_local(spec, complex_, data, prebuilt={id(child): proxy})
        assert model.model.embedder is proxy                  # used as it is, not built again
        assert model.score([data.instances[0]])[0].score is not None

    with open_built(LOCAL, child, complex_) as whole_system:  # opened on the whole system instead
        with pytest.raises(ValueError, match="built for a different system"):
            build_local(spec, complex_, data, prebuilt={id(child): whole_system})


def test_entity_subset_is_refused_where_it_cannot_be_applied(complex_):
    """entity_subset is refused where no model applies it, and where there is no system for it."""
    from evedesign.remote.build import build_local

    spec = {"class": "evedesign.samplers.gibbs:GibbsSampler", "args": {"num_sweeps": 1},
            "build_args": {"entity_subset": [1]}, "models": {"scorers": [MW]}}
    with pytest.raises(ValueError, match="nothing applies it here"):
        build_local(spec, complex_)
    with pytest.raises(ValueError, match="needs a system"):
        build_local({**MW, "wrap": [SUBSET], "build_args": {"entity_subset": [1]}})


def keep(cls):
    return cls


def pair(cls, a: int = 0, b: list | None = None):
    class Pair(cls):
        pass

    return Pair


def test_wrapping_is_safe_with_user_specs():
    from evedesign.remote.wrapping import apply_wraps

    # the allowlist is checked before any import
    with pytest.raises(PermissionError, match="no_such_module:f"):
        apply_wraps(MolecularWeightRestraint, ["no_such_module:f"], allowed=[SUBSET])
    # argument order does not make a different class
    pair_ = f"{__name__}:pair"
    assert apply_wraps(MolecularWeightRestraint, [{"factory": pair_, "args": {"a": 1, "b": [2]}}]) is \
        apply_wraps(MolecularWeightRestraint, [{"factory": pair_, "args": {"b": [2], "a": 1}}])
    # a factory returning its input does not relabel the plain class
    assert apply_wraps(MolecularWeightRestraint, [f"{__name__}:keep"]) is MolecularWeightRestraint
    # wrapped CPU models do not claim a GPU (wrappers expose these as properties)
    from evedesign.remote.worker import _uses_gpu
    assert not _uses_gpu(apply_wraps(MolecularWeightRestraint, [SUBSET]))
