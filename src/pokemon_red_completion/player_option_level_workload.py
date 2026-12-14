"""Portable measured XP work, with no identity or promised completion cost."""

from dataclasses import asdict, dataclass
from math import log

LEVEL_WORKLOAD_SCHEMA = "pokemon.core.option-level-workload.v1"
LEVEL_WORKLOAD_NAMES = ("present", "current_level", "target_level", "level_gain", "remaining_xp")


@dataclass(frozen=True, slots=True)
class OptionLevelWorkload:
    current_level: int
    target_level: int
    remaining_xp: int

    def __post_init__(self):
        if (type(self.current_level) is not int or type(self.target_level) is not int
                or not 1 <= self.current_level < self.target_level <= 100):
            raise ValueError("level workload requires a bounded actual level-up")
        if type(self.remaining_xp) is not int or not 1 <= self.remaining_xp <= 2_000_000:
            raise ValueError("level workload requires observed positive remaining XP")

    def vector(self):
        return (1., self.current_level / 100, self.target_level / 100,
                (self.target_level - self.current_level) / 100, self.remaining_xp / 2_000_000)

    def public_dict(self):
        return dict(schema=LEVEL_WORKLOAD_SCHEMA, **asdict(self))

    @classmethod
    def from_public(cls, document):
        names = set(cls.__dataclass_fields__)
        if (not isinstance(document, dict) or set(document) != names | {"schema"}
                or document['schema'] != LEVEL_WORKLOAD_SCHEMA):
            raise ValueError("level workload document differs")
        return cls(**{name: document[name] for name in names})


def level_workload_feature_names():
    return tuple("level_workload." + name for name in LEVEL_WORKLOAD_NAMES)


def level_workload_vector(workload):
    return (0.,) * len(LEVEL_WORKLOAD_NAMES) if workload is None else workload.vector()


def weight_training_probe(probabilities, remaining_xp, probe_xp):
    """Weight an existing recovery draw by one observed dose of trainee XP."""
    if type(probe_xp) is not int or probe_xp <= 0:
        raise ValueError("training probe requires positive observed XP")

    weights = tuple(
        probability * min(1.0, probe_xp / remaining)
        if remaining is not None
        else probability
        for probability, remaining in zip(probabilities, remaining_xp, strict=True)
    )
    total = sum(weights)
    if total <= 0.0:
        raise ValueError("training probe has no available probability mass")
    if weights == tuple(probabilities):
        return weights
    return tuple(weight / total for weight in weights)


def scores_with_training_workload(scores, remaining_xp, probe_xp):
    """Apply the observed training weight before ranking model scores."""
    if type(probe_xp) is not int or probe_xp <= 0:
        raise ValueError("training probe requires positive observed XP")

    return tuple(
        score + log(probe_xp / remaining)
        if score is not None and remaining is not None and remaining > probe_xp
        else score
        for score, remaining in zip(scores, remaining_xp, strict=True)
    )
