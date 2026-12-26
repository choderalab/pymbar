import numpy as np

from pymbar.utils import ParameterError, check_w_normalized


def test_weight_finiteness():
    weights = np.full((2, 2), 0.5)
    counts = np.ones(2)
    check_w_normalized(weights, counts)
    weights[0, 0] = np.nan
    with np.testing.assert_raises(ParameterError):
        check_w_normalized(weights, counts)
