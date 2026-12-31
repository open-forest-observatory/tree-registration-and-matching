import argparse
import json
from pathlib import Path
from typing import Optional

import geopandas as gpd
import pandas as pd

from tree_registration_and_matching.eval import compare_field_drone_attributes
from tree_registration_and_matching.utils import remap_classes_from_file


def score_classified_trees(
    dataset_id: str,
    tree_predictions_file: Path,
    metrics_file: Path,
    reference_attribute: str,
    prediction_attribute: str,
    confusion_matrix_file: Optional[Path] = None,
    reference_class_remap_file: Optional[Path] = None,
    prediction_class_remap_file: Optional[Path] = None,
    filter_dead_trees: bool = False,
    filter_unpredicted_trees: bool = False,
    live_dead_attribute: Optional[str] = None,
    dead_value: str = "Dead",
) -> dict:
    """Score per-tree class predictions against a reference attribute on the same trees.

    Each row of the tree predictions file is a matched tree carrying both the reference value
    (e.g. field-observed species) and the predicted value. Trees are modified, in order, by a
    series of optional operations: live/dead filter, reference class remapping, whether they received
    a prediction, and prediction class remapping. A classification report is computed on the
    remaining trees and written, along with counts of how many trees each filtering step removed,
    to the metrics file.

    Args:
        dataset_id (str):
            Identifier for the dataset, used in log messages and recorded in the metrics.
        tree_predictions_file (Path):
            Vector file of matched trees. Must contain "unique_ID", the reference attribute, the
            prediction attribute and, if filtering dead trees, the live/dead attribute.
        metrics_file (Path):
            Path to write the metrics to as JSON.
        reference_attribute (str):
            Column holding the reference (ground truth) class.
        prediction_attribute (str):
            Column holding the predicted class. Trees with no value are dropped if
            filtered_unpredicted_trees is True.
        confusion_matrix_file (Path, optional):
            Path to save the confusion matrix figure to. If None, it is not saved. Defaults to None.
        reference_class_remap_file (Path, optional):
            JSON file mapping reference values to class names. Trees whose reference value is not a
            key are dropped. If None, no remapping is done. Defaults to None.
        prediction_class_remap_file (Path, optional):
            JSON file mapping predicted values to class names. Trees whose predicted value is not a
            key are dropped. If None, no remapping is done. Defaults to None.
        filter_dead_trees (bool, optional):
            Drop trees whose live/dead attribute is anything other than "Live". Defaults to False.
        filter_unpredicted_trees (bool, optional):
            Drop trees for which the prediction is null (missing). Otherwise, they will always
            detract from recall for the corresponding class, but have no impact on precision.
            Defaults to False.
        live_dead_attribute (str, optional):
            Column holding the live/dead prediction. Required if filter_dead_trees is set.
            Defaults to None.
        dead_value (str, optional):
            Value representing dead trees. Used when filtered_dead_trees=True. Defualts to "Dead".

    Raises:
        ValueError: If any tree is missing a reference value.

    Returns:
        dict: The metrics that were written to the metrics file.
    """
    trees = gpd.read_file(tree_predictions_file)

    # Track how many trees are removed by each filtering step
    tree_counts = {"n_matched_trees": len(trees)}

    # Every matched tree should have a reference value, so a missing one indicates a problem
    # with the input data
    missing_reference = trees[reference_attribute].isna()
    if missing_reference.any():
        raise ValueError(
            f"[{dataset_id}] {missing_reference.sum()} of {len(trees)} trees have no value for "
            f"the reference attribute '{reference_attribute}'. Tree unique_IDs: "
            f"{trees.loc[missing_reference, 'unique_ID'].tolist()}"
        )
    trees[reference_attribute] = trees[reference_attribute].astype(str)

    if filter_dead_trees:
        status = trees[live_dead_attribute]
        live_trees = trees[status != dead_value]
        tree_counts["n_dropped_dead"] = len(trees) - len(live_trees)
        trees = live_trees

    # Remap the reference values to the class names, dropping any that are not in the
    # remapping.
    if reference_class_remap_file:
        trees, unmapped_values = remap_classes_from_file(
            trees, reference_attribute, reference_class_remap_file
        )
        tree_counts["n_dropped_unmapped_reference"] = sum(unmapped_values.values())
        tree_counts["unmapped_reference_values"] = unmapped_values

    # Drop trees which have no prediction if requested
    if filter_unpredicted_trees:
        missing_prediction = trees[prediction_attribute].isna()
        tree_counts["n_dropped_no_prediction"] = int(missing_prediction.sum())
        tree_counts["no_prediction_unique_IDs"] = (
            trees.loc[missing_prediction, "unique_ID"].astype(str).tolist()
        )
        trees = trees[~missing_prediction].copy()

    # Set aside any trees without a prediction, so the remapping below can't drop them. They are
    # labeled "None", which is not scored as a class but does count against recall.
    unpredicted = trees[prediction_attribute].isna()
    unpredicted_trees = trees[unpredicted].copy()
    unpredicted_trees[prediction_attribute] = "None"
    trees = trees[~unpredicted].copy()
    trees[prediction_attribute] = trees[prediction_attribute].astype(str)

    # Remap the predicted values to the class names, dropping any that are not in the remapping.
    if prediction_class_remap_file:
        trees, unmapped_values = remap_classes_from_file(
            trees, prediction_attribute, prediction_class_remap_file
        )
        tree_counts["n_dropped_unmapped_prediction"] = sum(unmapped_values.values())
        tree_counts["unmapped_prediction_values"] = unmapped_values

    # Add the trees without a prediction back in
    trees = pd.concat([trees, unpredicted_trees])
    trees[prediction_attribute] = trees[prediction_attribute].astype(str)

    tree_counts["n_evaluated_trees"] = len(trees)
    print(f"[{dataset_id}] Tree counts: {json.dumps(tree_counts, indent=2)}")

    # The reference and predicted classes are both columns of the same rows, so every row is
    # its own match
    trees = trees.reset_index(drop=True)
    indices = trees.index.to_numpy()
    classification_report = compare_field_drone_attributes(
        field_trees=trees,
        drone_trees=trees,
        matched_field_trees_indices=indices,
        matched_drone_trees_indices=indices,
        field_trees_attribute=reference_attribute,
        drone_trees_attribute=prediction_attribute,
        categorical=True,
        vis_savefile=confusion_matrix_file,
    )

    metrics = {
        "dataset_id": dataset_id,
        "reference_attribute": reference_attribute,
        "reference_class_remap_file": (
            str(reference_class_remap_file) if reference_class_remap_file else ""
        ),
        "prediction_class_remap_file": (
            str(prediction_class_remap_file) if prediction_class_remap_file else ""
        ),
        "filter_dead_trees": filter_dead_trees,
        "tree_counts": tree_counts,
        "classification_report": classification_report,
    }
    print(
        f"[{dataset_id}] Classification report: "
        f"{json.dumps(metrics, indent=2, default=str)}"
    )
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_file, "w") as f:
        # Convert any numpy scalars to native python types
        json.dump(
            metrics,
            f,
            indent=2,
            default=lambda x: x.item() if hasattr(x, "item") else str(x),
        )

    return metrics


def parse_args():
    """Parse and return arguments.

    Returns:
        argparse.Namespace: Arguments
    """
    description = (
        "Score per-tree class predictions against a reference attribute and write a "
        "classification report to a JSON metrics file.\n\n"
        "All arguments are passed to "
        "tree_registration_and_matching.entrypoints.score_classified_trees.score_classified_trees "
        "which has the following documentation:\n\n" + score_classified_trees.__doc__
    )
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        "--dataset-id",
        required=True,
        help="Identifier for the dataset, used in log messages and recorded in the metrics.",
    )
    parser.add_argument(
        "--tree-predictions-file",
        type=Path,
        required=True,
        help="Vector file of matched trees with reference and predicted attributes.",
    )
    parser.add_argument(
        "--metrics-file",
        type=Path,
        required=True,
        help="Path to write the metrics to as JSON.",
    )
    parser.add_argument(
        "--reference-attribute",
        required=True,
        help="Column holding the reference (ground truth) class.",
    )
    parser.add_argument(
        "--prediction-attribute",
        required=True,
        help="Column holding the predicted class.",
    )
    parser.add_argument(
        "--confusion-matrix-file",
        type=Path,
        help="Path to save the confusion matrix figure to.",
    )
    parser.add_argument(
        "--reference-class-remap-file",
        type=Path,
        help="JSON file mapping reference values to class names. Unmapped trees are dropped.",
    )
    parser.add_argument(
        "--prediction-class-remap-file",
        type=Path,
        help="JSON file mapping predicted values to class names. Unmapped trees are dropped.",
    )
    parser.add_argument(
        "--filter-dead-trees",
        action="store_true",
        help="Drop trees whose live/dead attribute is not 'Live'. Requires --live-dead-attribute.",
    )
    parser.add_argument(
        "--live-dead-attribute",
        help="Column holding the live/dead prediction.",
    )
    parser.add_argument(
        "--dead-value",
        help="Value representing dead trees. Used when --filtere-dead-trees. Defualts to 'Dead'",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    score_classified_trees(**vars(args))
