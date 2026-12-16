def broadcast_shapes(shape_a: tuple[int, ...], shape_b: tuple[int, ...]) -> tuple[int, ...] | None:
    """
    Mirrors NumPy/PyTorch's broadcasting rule for determining the
    result shape of an elementwise operation between two arrays.

    Returns:
        the broadcast result shape, or None if the two shapes are
        incompatible.
    """
    # TODO: Align the two shapes from the RIGHT by padding the shorter
    # one with 1s on the LEFT. Then, for each pair of aligned
    # dimensions: they're compatible if they're equal, or either one
    # is 1 (the size-1 dimension "stretches" to match). The result
    # dimension is max(dim_a, dim_b). If any pair is incompatible
    # (neither equal nor either 1), return None.
    ndim = max(len(shape_a), len(shape_b))
    a = (1,) * (ndim - len(shape_a)) + shape_a
    b = (1,) * (ndim - len(shape_b)) + shape_b
    ans = []
    for dim_a, dim_b in zip(a, b):
        if dim_a == dim_b:
            ans.append(dim_a)
        elif dim_a == 1:
            ans.append(dim_b)
        elif dim_b == 1:
            ans.append(dim_a)
        else:
            return None
    return tuple(ans)
