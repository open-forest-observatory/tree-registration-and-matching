import geopandas as gpd
import pytest
from shapely.geometry import Point, box

from tree_registration_and_matching.eval import compute_fraction_matched


def test_compute_fraction_matched():
    """Only trees over the height threshold, and within the bounds if given, are counted."""
    field_trees = gpd.GeoDataFrame(
        {"height": [20.0, 20.0, 20.0, 20.0, 5.0]},
        geometry=[Point(0, 0), Point(1, 1), Point(2, 2), Point(100, 100), Point(3, 3)],
        crs=32610,
    )
    matched_trees = gpd.GeoDataFrame(
        {"height_field": [20.0, 5.0]},
        geometry=[Point(0, 0), Point(3, 3)],
        crs=32610,
    )

    # One of the four tall field trees is matched; the short ones are ignored
    assert compute_fraction_matched(field_trees, matched_trees, min_height=10) == 0.25

    # The bounds exclude the far-away field tree
    bounds = gpd.GeoDataFrame(geometry=[box(-1, -1, 10, 10)], crs=32610)
    assert compute_fraction_matched(
        field_trees, matched_trees, min_height=10, bounds=bounds
    ) == pytest.approx(1 / 3)
