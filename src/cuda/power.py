"""NumPy-compatible power at the CPU/GPU boundary.

CUDA libdevice pow and NumPy pow can differ by one ulp. Ranking the result can
turn that difference into a different tie group and materially change IC.
Use the original NumPy operation for this step, returning a device array for
surrounding calculations. No rounding/tie tolerance is added.
"""
import numpy as np

from .common import cp


def numpy_power(base, exponent, *, operator=False):
    base = cp.asnumpy(base) if isinstance(base, cp.ndarray) else base
    exponent = cp.asnumpy(exponent) if isinstance(exponent, cp.ndarray) else exponent
    with np.errstate(all='ignore'):
        result = base ** exponent if operator else np.power(base, exponent)
    return cp.asarray(result)
