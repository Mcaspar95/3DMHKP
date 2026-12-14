"""Explicit backend selection. Native failures never silently fall back."""
import os

def native_enabled():
    backend=os.environ.get('PACKING_BOUNDS_BACKEND','native')
    if backend not in ('native','python'):
        raise ValueError('PACKING_BOUNDS_BACKEND must be native or python')
    return backend=='native'
