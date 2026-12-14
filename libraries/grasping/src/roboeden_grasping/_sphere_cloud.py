"""Warp BVH for exact nearest point tests against gripper spheres on CUDA."""

import torch
import warp as wp


@wp.kernel
def _nearest(
    tree: wp.uint64,
    xyz: wp.array(dtype=wp.vec3),
    balls: wp.array(dtype=wp.vec4),
    padding: float,
    matched: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    s = balls[i]
    p = wp.vec3(s[0], s[1], s[2])
    r = wp.vec3(s[3] + padding + 0.000001)
    query = wp.bvh_query_aabb(tree, p - r, p + r)
    j = int(0)
    best = float(1.0e30)
    match = wp.vec3(1.0e15)
    while wp.bvh_query_next(query, j):
        d = wp.length_sq(p - xyz[j])
        if d < best:
            best = d
            match = xyz[j]
    matched[i] = match


def tensor(a):
    return torch.as_tensor(a, device="cuda:0", dtype=torch.float32)


def posed(T, balls):
    centers = balls[None, :, :3] @ T[:, :3, :3].transpose(1, 2) + T[:, None, :3, 3]
    return torch.cat((centers, balls[None, :, 3:].expand(len(T), -1, -1)), -1)


class Cloud:
    def __init__(self, points, radius):
        wp.init()
        self.radius = float(radius)
        self.points = tensor(points).contiguous()
        self.tree = None
        if len(points):
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(0))):
                self.xyz = wp.from_torch(self.points, dtype=wp.vec3)
                self.tree = wp.Bvh(self.xyz, self.xyz)

    def free(self, spheres):
        b, n, _ = spheres.shape
        if not b or not n or self.tree is None:
            return torch.ones(b, dtype=torch.bool, device=spheres.device)
        balls = spheres.reshape(-1, 4).contiguous()
        nearest = balls.new_empty((len(balls), 3))
        wp.launch(
            _nearest,
            dim=len(balls),
            inputs=[
                self.tree.id,
                self.xyz,
                wp.from_torch(balls, dtype=wp.vec4),
                self.radius,
                wp.from_torch(nearest, dtype=wp.vec3),
            ],
            stream=wp.stream_from_torch(torch.cuda.current_stream(0)),
        )
        # There is one nearest point per sphere. Contact at the padded radius blocks.
        distance = torch.linalg.vector_norm(nearest - balls[:, :3], dim=-1)
        clearance = distance - balls[:, 3]
        return (clearance.view(b, n) > self.radius).all(1)
