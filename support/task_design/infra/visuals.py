"""Shared camera labels for transports, request fingerprints and transcript replay."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ReferenceView:
    camera_name: str
    state: str


def label(source):
    if isinstance(source, ReferenceView):
        return f"Source camera: {source.camera_name}; reference only: {source.state} (not the starting state)"
    return "Source camera: " + source


def fields(source):
    if isinstance(source, ReferenceView):
        return {"camera_name": source.camera_name, "state": source.state}
    return {"camera_name": source}
