import geopandas as gpd
from shapely.geometry import Point

from tree_registration_and_matching.utils import drop_dead_trees, remap_classes


def make_trees(**columns):
    n_trees = len(next(iter(columns.values())))
    return gpd.GeoDataFrame(
        columns, geometry=[Point(i, i) for i in range(n_trees)], crs=26910
    )


def test_remap_classes():
    """Mapped values are replaced and unmapped trees are dropped, keeping the original index."""
    trees = make_trees(species=["PIPO", "ABCO", "QUKE", "PIPO"])

    remapped = remap_classes(trees, "species", {"PIPO": "pine", "ABCO": "fir"})

    assert remapped["species"].tolist() == ["pine", "fir", "pine"]
    assert remapped.index.tolist() == [0, 1, 3]
    # The input is not modified
    assert trees["species"].tolist() == ["PIPO", "ABCO", "QUKE", "PIPO"]


def test_drop_dead_trees():
    """Anything other than the live value is dropped, including missing values."""
    trees = make_trees(status=["Live", "Dead", None, "live", "Live"])

    live = drop_dead_trees(trees, "status")

    assert live.index.tolist() == [0, 4]
