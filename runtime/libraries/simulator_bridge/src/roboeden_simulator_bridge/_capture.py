"""Reusable conversion workspace; returned images never alias scratch arrays."""
import numpy as np


class CaptureWorkspace:
    def __init__(self, shape, color_dtype):
        self.channel = np.empty(shape, dtype=color_dtype)
        self.valid = np.empty(shape, dtype=bool)
        self.mask = np.empty(shape, dtype=bool)

    def rgb(self, color):
        # A contiguous plane avoids the large strided HxWx3 float temporaries
        # produced by slicing RGBA. Keep multiply -> clip -> uint8 semantics.
        rgb = np.empty((*color.shape[:2], 3), dtype=np.uint8)
        for channel in range(3):
            np.multiply(color[..., channel], 255, out=self.channel)
            np.clip(self.channel, 0, 255, out=self.channel)
            np.copyto(rgb[..., channel], self.channel, casting='unsafe')
        return rgb

    def depth(self, position, depth_range_m=None):
        z = position[..., 2]
        np.less(position[..., 3], 1, out=self.valid)
        np.isfinite(z, out=self.mask)
        np.logical_and(self.valid, self.mask, out=self.valid)
        np.less(z, 0, out=self.mask)
        np.logical_and(self.valid, self.mask, out=self.valid)
        depth = np.empty(z.shape, dtype=np.float32)
        np.negative(z, out=depth)
        if depth_range_m is not None:
            np.greater_equal(depth, depth_range_m[0], out=self.mask)
            np.logical_and(self.valid, self.mask, out=self.valid)
            np.less_equal(depth, depth_range_m[1], out=self.mask)
            np.logical_and(self.valid, self.mask, out=self.valid)
        np.logical_not(self.valid, out=self.mask)
        np.copyto(depth, 0, where=self.mask)
        return depth
