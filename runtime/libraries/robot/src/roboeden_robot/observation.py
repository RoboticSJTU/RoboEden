"""Explicit owned observation snapshots, independent of later captures."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ObservationContext:
    joints: np.ndarray
    T_world_root: np.ndarray
    T_root_eef: np.ndarray
    images: object
    configuration: object
    observation_id: str = ''
    owner: object = None
