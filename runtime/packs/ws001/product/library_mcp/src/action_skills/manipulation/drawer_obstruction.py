"""Report the observed high spot that blocked a drawer closure."""
import numpy as np


class DrawerObstruction(ValueError):
    def __init__(self, reason, points, up, clearance):
        super().__init__(reason)
        heights = points @ up
        peak = points[np.argmax(heights)]
        self.points = points[(heights >= heights.max() - .006) &
                             (np.linalg.norm(points - peak, axis=1) <= .045)]
        self.highest = float(heights.max())
        self.peak = peak
        self.clearance = float(clearance)

    def location(self, snapshot):
        views = []
        for name, frame in snapshot.images.items():
            transform = np.linalg.inv(frame.T_world_camera) @ snapshot.T_world_root
            camera = self.points @ transform[:3, :3].T + transform[:3, 3]
            camera = camera[camera[:, 2] > 0]
            if not len(camera):
                continue
            projected = camera @ frame.K.T
            pixels = np.rint(projected[:, :2] / projected[:, 2, None] - frame.pixel_center_offset).astype(int)
            size = np.array(frame.depth.shape[::-1])
            valid = np.all((pixels >= 0) & (pixels < size), axis=1)
            pixels, camera = pixels[valid], camera[valid]
            depths = frame.depth[pixels[:, 1], pixels[:, 0]]
            pixels = pixels[abs(depths - camera[:, 2]) < .012]
            if len(pixels):
                # Highlight the obstructing ridge. Whole-object localization
                # for a new grasp still uses the corresponding current RGB.
                low = np.maximum(0, pixels.min(0) - 4)
                high = np.minimum(size, pixels.max(0) + 5)
                views.append(dict(camera_id=name, bbox_xyxy=np.r_[low/size, high/size].tolist()))
        return dict(observation=snapshot.observation_id, high_spot_hints=views,
                    high_spot_root_m=self.peak.tolist(), sampled_top_height_m=self.highest,
                    estimated_cabinet_clearance_height_m=self.clearance)
