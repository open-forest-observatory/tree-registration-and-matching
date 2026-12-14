import geopandas as gpd
import pytest
from shapely.geometry import Point

from tree_registration_and_matching.entrypoints.score_classified_trees import (
    score_classified_trees,
)


def test_missing_reference_value_raises(tmp_path):
    """A tree without a reference value must raise rather than being scored as the class 'nan'."""
    trees = gpd.GeoDataFrame(
        {
            "unique_ID": ["1", "2", "3"],
            "species": ["PIPO", None, "ABCO"],
            "predicted_species": ["PIPO", "PIPO", "ABCO"],
        },
        geometry=[Point(0, 0), Point(1, 1), Point(2, 2)],
        crs=26910,
    )
    tree_predictions_file = tmp_path / "trees.gpkg"
    trees.to_file(tree_predictions_file)

    with pytest.raises(ValueError, match="no value for the reference attribute"):
        score_classified_trees(
            dataset_id="test",
            tree_predictions_file=tree_predictions_file,
            metrics_file=tmp_path / "metrics.json",
            reference_attribute="species",
            prediction_attribute="predicted_species",
        )
