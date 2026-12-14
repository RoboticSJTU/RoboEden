"""Optional pointcloud accelerators shared by the perception entry points."""
import numpy as np

try:
    from roboeden_pointcloud._roi import project_mask, workers
except ModuleNotFoundError as exc:
    if exc.name != "roboeden_pointcloud._roi":
        raise
    project_mask = workers = None

try:
    from roboeden_pointcloud._rows import unique_rows
except ModuleNotFoundError as exc:
    if exc.name != "roboeden_pointcloud._rows":
        raise
    unique_rows = np.unique
