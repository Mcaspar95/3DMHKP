"""Per-instance box orientation policy, propagated through nested solvers."""


def rotation_policy(instance, allow_rotations=None):
    """Apply an explicit override without mutating the caller's instance.

    None inherits the instance setting; absent settings retain legacy rotations.
    Axis order is the order of dimensions in the instance, not sorted dimensions.
    """
    if allow_rotations is None:
        return instance
    return {**instance, 'allow_rotations': bool(allow_rotations)}


def shape_key(instance, customer):
    dims = tuple(instance['items'][customer])
    return tuple(sorted(dims)) if instance.get('allow_rotations', True) else dims
