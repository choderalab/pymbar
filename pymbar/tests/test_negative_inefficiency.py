import numpy as np

from pymbar.timeseries import subsample_correlated_data
from pymbar.utils import ParameterError


def test_negative_inefficiency():
    values = np.arange(6)
    for conservative in (True, False):
        with np.testing.assert_raises(ParameterError):
            subsample_correlated_data(values, g=-2, conservative=conservative)
    assert list(subsample_correlated_data(values, g=2)) == [0, 2, 4]
