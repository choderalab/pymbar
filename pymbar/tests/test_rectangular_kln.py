import numpy as np

from pymbar.utils import kln_to_kn


def test_rectangular_kln_without_counts():
    for k, l in ((2, 3), (3, 2)):
        samples = np.arange(k * l * 4).reshape(k, l, 4)
        expected = np.concatenate(list(samples), axis=1)
        np.testing.assert_array_equal(kln_to_kn(samples), expected)
        counts = np.full(k, 4)
        np.testing.assert_array_equal(kln_to_kn(samples, counts), expected)
