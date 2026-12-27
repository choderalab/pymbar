import numpy as np

from pymbar.timeseries import normalized_fluctuation_correlation_function


def test_zero_lag():
    x = np.arange(5.0)
    result = normalized_fluctuation_correlation_function(x, N_max=0)
    np.testing.assert_allclose(result, [1])
