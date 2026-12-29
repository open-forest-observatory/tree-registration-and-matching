import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from tree_registration_and_matching.example_data import simulate_tree_maps
from tree_registration_and_matching.utils import (
    compute_relative_translation,
    drop_dead_trees,
    remap_classes,
    translate_by_shift,
    ensure_height_is_present,
)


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


def test_ensure_height_is_present():
    """Height comes from height, then height_allometric, then DBH; other rows are dropped."""
    nan = float("nan")
    trees = make_trees(
        height=[10.0, nan, nan, nan, 12.0],
        height_allometric=[nan, 8.0, nan, nan, 99.0],
        dbh=[nan, nan, 30.0, nan, nan],
    )
    original = trees.copy()

    with_height = ensure_height_is_present(trees)

    # Every remaining tree has a height
    assert with_height["height"].notna().all()
    # Rows with any of height, height_allometric, or dbh are kept; the row with none is dropped
    assert with_height.index.tolist() == [0, 1, 2, 4]
    # Measured height takes precedence, then the pre-computed allometric height
    assert with_height.loc[[0, 1, 4], "height"].tolist() == [10.0, 8.0, 12.0]
    # The input is not modified
    pd.testing.assert_frame_equal(trees, original)


def test_translate_by_shift(tmp_path, shift_x=1.0, shift_y=-2.0, CRS=3310):
    """Shifting trees with translate_by_shift and recovering the shift is a round trip."""
    example_trees = simulate_tree_maps(CRS=CRS)["obs"]

    shift_file = tmp_path / "shift.csv"
    unshifted_trees_file = tmp_path / "unshifted.gpkg"
    shifted_trees_file = tmp_path / "shifted.gpkg"
    shifted_perturbed_trees_file = tmp_path / "shifted_perturbed.gpkg"

    example_trees.to_file(unshifted_trees_file)
    pd.DataFrame(
        {
            "estimated_shift_x": [shift_x],
            "estimated_shift_y": [shift_y],
            "shift_CRS": [CRS],
        }
    ).to_csv(shift_file, index=False)

    translated_trees = translate_by_shift(shift_file, example_trees)
    translated_trees.to_file(shifted_trees_file)

    extracted_shift = compute_relative_translation(
        reference_trees_path=unshifted_trees_file, shifted_trees_path=shifted_trees_file
    )

    assert extracted_shift.estimated_shift_x.iloc[0] == pytest.approx(shift_x)
    assert extracted_shift.estimated_shift_y.iloc[0] == pytest.approx(shift_y)
    assert extracted_shift.shift_CRS.iloc[0] == CRS

    # Perturb the first tree so the displacements are no longer a single translation
    perturbed = translated_trees.index[:1]
    translated_trees.loc[perturbed, "geometry"] = translated_trees.loc[
        perturbed
    ].translate(xoff=1.0, yoff=1.0)
    translated_trees.to_file(shifted_perturbed_trees_file)

    with pytest.raises(ValueError, match="residual"):
        compute_relative_translation(
            reference_trees_path=unshifted_trees_file,
            shifted_trees_path=shifted_perturbed_trees_file,
        )
