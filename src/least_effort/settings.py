"""Least-effort engine settings: one model for the CLI, saved runs and result metadata.

Independent of `aco_router.settings`; unknown sections and keys are rejected.
"""
import configparser
import math
from dataclasses import asdict, dataclass, field, fields

DEFAULT_CONFIG = "least_effort.ini"


@dataclass
class Effort:
    # Level walking pace that one equivalent minute is normalised against.
    reference_pace_m_per_min: float = 80.
    # Along-route grade limits (%); steeper movements are infeasible.
    max_uphill_grade_pct: float = 45.
    max_downhill_grade_pct: float = 45.
    # Surface factor for cells off any mapped network until vegetation data are used.
    off_network_factor: float = 1.5

    def validate(self):
        if not 0 < self.reference_pace_m_per_min < math.inf:
            raise ValueError("reference_pace_m_per_min must be positive")
        for name in ("max_uphill_grade_pct", "max_downhill_grade_pct"):
            if not 0 < getattr(self, name) <= 100:
                raise ValueError(f"{name} must be in (0, 100]")
        if not 1 <= self.off_network_factor < math.inf:
            raise ValueError("off_network_factor must be at least 1")


@dataclass
class Search:
    time_limit_s: float = 60.
    # 0: no limit of the engine's own.
    memory_limit_mb: float = 0.

    def validate(self):
        if not 0 < self.time_limit_s < math.inf:
            raise ValueError("time_limit_s must be positive")
        if not 0 <= self.memory_limit_mb < math.inf:
            raise ValueError("memory_limit_mb must not be negative")


SECTIONS = {"effort": Effort, "search": Search}


@dataclass
class Settings:
    effort: Effort = field(default_factory=Effort)
    search: Search = field(default_factory=Search)

    def validate(self):
        self.effort.validate()
        self.search.validate()
        return self

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        unknown = set(values) - set(SECTIONS)
        if unknown:
            raise ValueError(f"Unknown configuration section: {sorted(unknown)[0]}")
        parts = {}
        for name, model in SECTIONS.items():
            given = dict(values.get(name, {}))
            known = {f.name for f in fields(model)}
            extra = set(given) - known
            if extra:
                raise ValueError(f"Unknown setting: {name}.{sorted(extra)[0]}")
            parts[name] = model(**{k: float(v) for k, v in given.items()})
        return cls(**parts).validate()

    @classmethod
    def from_ini(cls, path=DEFAULT_CONFIG):
        ini = configparser.ConfigParser()
        if not ini.read(path):
            raise FileNotFoundError(path)
        return cls.from_dict({name: dict(ini[name]) for name in ini.sections()})
