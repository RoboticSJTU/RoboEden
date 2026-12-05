"""Local parallel-jaw contact mechanics; all lengths use the gripper frame."""
from dataclasses import dataclass, fields
import math

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ContactPolicy:
    """Optional cross-gripper settings; distances are fractions or cell counts."""
    tip_only_cells: float = 1.0
    shallow_halfpads: float = 0.75
    weak_contact_penalty: float = 0.25

    @classmethod
    def read(cls, table):
        names = {f.name for f in fields(cls)}
        if not isinstance(table, dict) or table.keys()-names:
            raise ValueError('Unknown grasping_contact configuration')
        policy = cls(**table)
        for key in names:
            v = getattr(policy, key)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f'{key} must be a finite number')
        if not 0 < policy.tip_only_cells <= 2 or not 0 < policy.shallow_halfpads <= 2:
            raise ValueError('Contact seating limits must be in (0,2]')
        if not 0 <= policy.weak_contact_penalty <= 1:
            raise ValueError('weak_contact_penalty must be in [0,1]')
        return policy


def bilateral(local, normal, masks, grids, measured, half, spacing, mu, margin_deg, policy=ContactPolicy()):
    """Evaluate first-contact patches, preserving unknown as distinct from impossible.

    X closes; +Z approaches. The usable fingertip is at +half[1]. A cell
    deeper into the pad is farther BEHIND this tip, not lower in world Z.
    Contact directions for the preload are opposite at the two material surfaces.
    """
    batch = local.shape[0]
    nz = math.ceil(2 * half[1] / spacing)
    step = local.new_tensor(spacing)
    z = (torch.arange(nz, device=local.device) + .5) * step
    depth_by_column = (2 * half[1] - z).clamp(min=0)
    centers, directions, known, spreads, seats, max_depths = [], [], [], [], [], []
    for mask, grid in zip(masks, grids):
        count = mask.sum(1).clamp_min(1)
        obs = mask & measured
        nobs = obs.sum(1)
        # Prefer measured normals if present; never use inferred faces to veto.
        use = torch.where((nobs >= 3)[:, None], obs, mask)
        nmean = (normal * use[..., None]).sum(1) / use.sum(1).clamp_min(1)[:, None]
        direction = F.normalize(nmean, dim=1)
        directions.append(direction)
        angular_cos = (normal * direction[:, None]).sum(-1)
        # Bound the measured angular spread; noisy/curved patches cannot prove
        # impossibility from their mean. A separated single point cannot veto.
        spreads.append(torch.where(obs, angular_cos, 1.).amin(1).clamp(-1, 1).acos())
        known.append((nobs >= 3) & (nmean.norm(dim=1) > .90))
        centers.append((local * mask[..., None]).sum(1) / count[:, None])
        columns = grid.reshape(batch, -1, nz).sum(1)
        seats.append((columns * depth_by_column).sum(1) / columns.sum(1).clamp_min(1))
        # Upper bound, not a center estimate: clipping a partial distal
        # cell to zero before adding its half-width is conservative.
        max_depths.append(torch.where(columns > 0, depth_by_column + .5 * step, 0.).amax(1))

    chord = F.normalize(centers[1] - centers[0], dim=1)
    theta = math.atan(mu)
    margin = math.radians(margin_deg)
    # Each hypothetical inward force (+chord, -chord) must lie in its own
    # inward cone. Magnitude of its tangential component is sin(angle).
    cos_l = (-directions[0] * chord).sum(1).clamp(-1, 1)
    cos_r = (directions[1] * chord).sum(1).clamp(-1, 1)
    def reserve(c):
        return mu*c - (1-c.square()).clamp_min(0).sqrt()
    worst = torch.minimum(reserve(cos_l), reserve(cos_r))
    alignment = ((worst + mu) / (2*mu)).clamp(0, 1)
    sep = (-directions[0] * directions[1]).sum(1).clamp(-1, 1).acos()
    contradiction = (known[0] & known[1] &
                     (sep > 2*(theta+margin) + spreads[0] + spreads[1]))
    depth = torch.minimum(*seats)
    # Only measured bilateral extrema can certify a tip-only pinch. A thin
    # component seated well inside both pads need not be thick or fill a pad.
    tip_only = known[0] & known[1] & (torch.minimum(*max_depths) <= policy.tip_only_cells * spacing + 4*torch.finfo(local.dtype).eps*half[1])
    seat = (depth / max(half[1], spacing)).clamp(0, 1)
    return dict(cone_conflict=contradiction, tip_only=tip_only, seating_m=depth,
                left_cone_reserve=reserve(cos_l), right_cone_reserve=reserve(cos_r),
                left_seating_m=seats[0], right_seating_m=seats[1],
                observed_bilateral_normals=known[0] & known[1],
                cone_fit=alignment, seat_fit=seat)

def shallow_slip_penalty(pair, observed_fraction, half_depth, mu, policy):
    """Soft deficit only when shallow seating coincides with poor local directions.

    From mean bilateral measured fractions, 2*mean-1 is a conservative lower
    bound on the lesser observed fraction. A single entirely inferred side
    cannot trigger this penalty. This term does not change feasibility.
    """
    bilateral_evidence = (2 * observed_fraction - 1).clamp(0, 1)
    poor_cone = (-torch.minimum(pair['left_cone_reserve'], pair['right_cone_reserve']) / mu).clamp(0, 1)
    shallow = (1 - pair['seating_m'] / (policy.shallow_halfpads * half_depth)).clamp(0, 1)
    return policy.weak_contact_penalty * bilateral_evidence * poor_cone * shallow
