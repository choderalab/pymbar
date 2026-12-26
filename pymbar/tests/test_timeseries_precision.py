import numpy as np

from pymbar.timeseries import statistical_inefficiency


def test_float32_offset():
    values = np.repeat(np.array([1e8, 1e8 + 8], dtype=np.float32), 10)
    expected = statistical_inefficiency(values.astype(np.float64))
    np.testing.assert_allclose(statistical_inefficiency(values), expected)
