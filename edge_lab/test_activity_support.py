import numpy as np
from .activity_support import classify


def test_partition_and_bound():
    for flags, delta, expected in [
        ([], [], "empty"), ([False], [1], "neither"), ([True], [1], "shape_only"),
        ([False], [0], "range_only"), ([True, False], [1, 0], "disjoint")]:
        label, gap = classify(np.array(flags, dtype=bool), np.array(delta))
        assert label == expected and np.isnan(gap)
    assert classify(np.array([True, True, False]), np.array([-.3, -.1, .4])) == ("paired", .1)
    assert classify(np.array([True]), np.array([np.log(2)])) == ("paired", -np.log(2))
