"""Persistent reconstruction perception worker management."""
from roboeden_inference_runtime.client import connect_worker, RuntimeClient, RemoteError


def connect_or_start(*, options=None, directory=None, timeout_s=300):
    return connect_worker('segmentation', worker_module='roboeden_segmentation.worker',
                          options=options, directory=directory, timeout_s=timeout_s)
