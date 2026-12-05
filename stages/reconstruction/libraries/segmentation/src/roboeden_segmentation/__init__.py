"""Explicitly initialized, persistent SAM 3 image segmentation."""
from .api import SegmentationResult, initialize, segment, segment_instances

__all__ = ["initialize", "segment", "segment_instances", "SegmentationResult"]

from .api import ImageHandle, prepare_image, segment_prepared, release_image
from .postprocess import MaskFilterOptions, MaskFilterResult, filter_mask_geometry
__all__ += ["ImageHandle", "prepare_image", "segment_prepared", "release_image", "MaskFilterOptions", "MaskFilterResult", "filter_mask_geometry"]
