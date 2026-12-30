from unittest.mock import patch

import numpy as np

from pymbar.timeseries import detect_equilibration, detect_equilibration_binary_search


def test_equilibration_sample_count():
    series = np.arange(20.0)
    for search, estimator in (
        (detect_equilibration, "statistical_inefficiency"),
        (detect_equilibration_binary_search, "statistical_inefficiency_fft"),
    ):
        with patch("pymbar.timeseries." + estimator, return_value=1.0):
            start, g, effective = search(series)
        assert g == 1.0
        assert effective == len(series[start:])
