import json

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point

from tree_registration_and_matching.entrypoints.score_classified_trees import (
    score_classified_trees,
)


def write_trees_with_missing_predictions(tmp_path):
    """Write two PIPO and two ABCO trees, one of each with no prediction, to a gpkg."""
    trees = gpd.GeoDataFrame(
        {
            "unique_ID": ["1", "2", "3", "4"],
            "species": ["PIPO", "PIPO", "ABCO", "ABCO"],
            "predicted_species": ["PIPO", np.nan, "ABCO", None],
        },
        geometry=[Point(0, 0), Point(1, 1), Point(2, 2), Point(3, 3)],
        crs=26910,
    )
    tree_predictions_file = tmp_path / "trees.gpkg"
    trees.to_file(tree_predictions_file)
    return tree_predictions_file


def test_dead_tree_filtering(tmp_path):
    trees = gpd.GeoDataFrame(
        {
            "unique_ID": ["1", "2", "3", "4"],
            "species": ["PIPO", "PIPO", "ABCO", "ABCO"],
            "predicted_species": ["PIPO", "ABCO", "PIPO", "ABCO"],
            "live_dead": ["Live", "Dead", None, np.nan],
        },
        geometry=[Point(0, 0), Point(1, 1), Point(2, 2), Point(3, 3)],
        crs=26910,
    )
    tree_predictions_file = tmp_path / "trees.gpkg"
    trees.to_file(tree_predictions_file)

    # Test with dropping dead trees
    report = score_classified_trees(
        dataset_id="test",
        tree_predictions_file=tmp_path / "trees.gpkg",
        metrics_file=tmp_path / "metrics.json",
        reference_attribute="species",
        prediction_attribute="predicted_species",
        filter_dead_trees=True,
        live_dead_attribute="live_dead",
    )

    assert report["tree_counts"]["n_dropped_dead"] == 1
    assert report["classification_report"]["ABCO"]["recall"] == 0.5
    assert report["classification_report"]["PIPO"]["recall"] == 1.0

    # Test without dropping dead trees
    report = score_classified_trees(
        dataset_id="test",
        tree_predictions_file=tmp_path / "trees.gpkg",
        metrics_file=tmp_path / "metrics.json",
        reference_attribute="species",
        prediction_attribute="predicted_species",
        filter_dead_trees=False,
    )

    assert "n_dropped_dead" not in report["tree_counts"]
    assert report["classification_report"]["ABCO"]["recall"] == 0.5
    assert report["classification_report"]["PIPO"]["recall"] == 0.5


def test_missing_predictions_count_as_failures(tmp_path):
    """Trees without a prediction are kept and scored as incorrect."""
    report = score_classified_trees(
        dataset_id="test",
        tree_predictions_file=write_trees_with_missing_predictions(tmp_path),
        metrics_file=tmp_path / "metrics.json",
        reference_attribute="species",
        prediction_attribute="predicted_species",
    )

    # The null predictions should count as a failure
    assert report["classification_report"]["PIPO"]["recall"] == 0.5
    assert report["classification_report"]["ABCO"]["recall"] == 0.5

    assert list(sorted(report["classification_report"].keys())) == [
        "ABCO",
        "PIPO",
        "macro avg",
        "micro avg",
        "weighted avg",
    ]


def test_missing_predictions_with_noop_remap(tmp_path):
    """A no-op prediction remap does not change how missing predictions are scored."""
    remap_file = tmp_path / "remap.json"
    remap_file.write_text(json.dumps({"ABCO": "ABCO", "PIPO": "PIPO"}))

    report = score_classified_trees(
        dataset_id="test",
        tree_predictions_file=write_trees_with_missing_predictions(tmp_path),
        metrics_file=tmp_path / "metrics.json",
        reference_attribute="species",
        prediction_attribute="predicted_species",
        prediction_class_remap_file=remap_file,
    )

    # The null predictions should count as a failure
    assert report["classification_report"]["PIPO"]["recall"] == 0.5
    assert report["classification_report"]["ABCO"]["recall"] == 0.5

    assert list(sorted(report["classification_report"].keys())) == [
        "ABCO",
        "PIPO",
        "macro avg",
        "micro avg",
        "weighted avg",
    ]


def test_missing_predictions_filtered(tmp_path):
    """With filter_unpredicted_trees=True, trees without a prediction are dropped."""
    report = score_classified_trees(
        dataset_id="test",
        tree_predictions_file=write_trees_with_missing_predictions(tmp_path),
        metrics_file=tmp_path / "metrics.json",
        reference_attribute="species",
        prediction_attribute="predicted_species",
        filter_unpredicted_trees=True,
    )
    # The null predictions should be dropped, meaning each class will have perfect recall
    assert report["classification_report"]["PIPO"]["recall"] == 1.0
    assert report["classification_report"]["ABCO"]["recall"] == 1.0

    # Note that since all labels are evaluated, there is no "micro avg" key, it is
    # instead replaced with "accuracy"
    assert list(sorted(report["classification_report"].keys())) == [
        "ABCO",
        "PIPO",
        "accuracy",
        "macro avg",
        "weighted avg",
    ]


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


def test_reference_and_prediction_remapping(tmp_path):
    """Both class columns are remapped and trees with unmapped values in either are dropped."""
    trees = gpd.GeoDataFrame(
        {
            "unique_ID": ["1", "2", "3", "4", "5"],
            "species": ["PIPO", "ABCO", "PIPO", "QUKE", "ABCO"],
            "predicted_species": [
                "ponderosa",
                "white_fir",
                "white_fir",
                "ponderosa",
                "other",
            ],
        },
        geometry=[Point(i, i) for i in range(5)],
        crs=26910,
    )
    tree_predictions_file = tmp_path / "trees.gpkg"
    trees.to_file(tree_predictions_file)

    reference_class_remap_file = tmp_path / "reference_remap.json"
    reference_class_remap_file.write_text(json.dumps({"PIPO": "pine", "ABCO": "fir"}))
    prediction_class_remap_file = tmp_path / "prediction_remap.json"
    prediction_class_remap_file.write_text(
        json.dumps({"ponderosa": "pine", "white_fir": "fir"})
    )

    metrics = score_classified_trees(
        dataset_id="test",
        tree_predictions_file=tree_predictions_file,
        metrics_file=tmp_path / "metrics.json",
        reference_attribute="species",
        prediction_attribute="predicted_species",
        reference_class_remap_file=reference_class_remap_file,
        prediction_class_remap_file=prediction_class_remap_file,
    )

    tree_counts = metrics["tree_counts"]
    # Tree 4 is dropped by the reference remap and tree 5 by the prediction remap
    assert tree_counts["unmapped_reference_values"] == {"QUKE": 1}
    assert tree_counts["unmapped_prediction_values"] == {"other": 1}
    assert tree_counts["n_evaluated_trees"] == 3
    # Trees 1 and 2 are correct after remapping, tree 3 (pine predicted as fir) is not
    report = metrics["classification_report"]
    assert report["pine"]["support"] == 2
    assert report["accuracy"] == pytest.approx(2 / 3)
