"""Collision-free, lexicographically ordered integer packing for CUDA grids."""


def pack_indices(torch, *sets):
    """Return packed sets/lower/extents, or None when the exact range is too wide.

    Only six range scalars cross to the host. Python integer products prevent
    overflow during the fit check; no hashed or truncated coordinates are used.
    Callers handle empty sets before entering this function.
    """
    lower, upper = sets[0].amin(0), sets[0].amax(0)
    for keys in sets[1:]:
        lower = torch.minimum(lower, keys.amin(0))
        upper = torch.maximum(upper, keys.amax(0))
    bounds = torch.stack((lower, upper)).cpu().tolist()
    extents = tuple(int(b)-int(a)+1 for a,b in zip(*bounds))
    if extents[0]*extents[1]*extents[2] > torch.iinfo(torch.int64).max:
        return None
    packed = []
    for keys in sets:
        shifted = keys-lower
        packed.append((shifted[:,0]*extents[1]+shifted[:,1])*extents[2]+shifted[:,2])
    return packed, lower, extents
