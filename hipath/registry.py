from dataclasses import dataclass, field
from typing import Any, Dict

from hipath import compat  # noqa: F401  (sets up sys.path)


@dataclass
class RunContext:
    root: Any = None
    traversal_engine: Any = None
    backtracker: Any = None
    verifier: Any = None
    traversal_result: Any = None
    image_loader: Any = None
    best_node: Any = None


_RUNS: Dict[str, RunContext] = {}


def get_ctx(run_id: str) -> RunContext:
    if run_id not in _RUNS:
        _RUNS[run_id] = RunContext()
    return _RUNS[run_id]


def drop_ctx(run_id: str) -> None:
    _RUNS.pop(run_id, None)