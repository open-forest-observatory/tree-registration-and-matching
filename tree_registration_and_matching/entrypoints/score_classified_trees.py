import argparse
import json
from pathlib import Path
from typing import Optional

import geopandas as gpd

from tree_registration_and_matching.eval import compare_field_drone_attributes

# Name of the column holding the reference class after remapping
REFERENCE_CLASS = "reference_class"


def score_classified_trees(
    dataset_id: str,
    tree_predictions_file: Path,
    image_level_predictions_file: Path,
    metrics_file: Path,
    reference_attribute: str,
    prediction_attribute: str,
    confusion_matrix_file: Optional[Path] = None,
    class_remap_file: Optional[Path] = None,
    filter_dead_trees: bool = False,
    live_dead_attribute: Optional[str] = None,
) -> dict:
    """Score per-tree class predictions against a reference attribute on the same trees.

    Each row of the tree predictions file is a matched tree carrying both the reference value
    (e.g. field-observed species) and the predicted value (aggregated from image chips). Trees are
    filtered by the optional class remapping, the optional live/dead filter, and by whether they
    received a prediction. A classification report is computed on the remaining trees and written,
    along with counts of how many trees each filtering step removed, to the metrics file.

    Args:
        dataset_id (str):
            Identifier for the dataset, used in log messages and recorded in the metrics.
        tree_predictions_file (Path):
            Vector file of matched trees. Must contain "unique_ID", the reference attribute, the
            prediction attribute and, if filtering dead trees, the live/dead attribute.
        image_level_predictions_file (Path):
            JSON file whose keys are chip paths. The stem of each chip path must be the unique_ID
            of a tree in the tree predictions file.
        metrics_file (Path):
            Path to write the metrics to as JSON.
        reference_attribute (str):
            Column holding the reference (ground truth) class.
        prediction_attribute (str):
            Column holding the predicted class. Trees with no value are dropped.
        confusion_matrix_file (Path, optional):
            Path to save the confusion matrix figure to. If None, it is not saved. Defaults to None.
        class_remap_file (Path, optional):
            JSON file mapping reference values to class names. Trees whose reference value is not a
            key are dropped. If None, no remapping is done. Defaults to None.
        filter_dead_trees (bool, optional):
            Drop trees whose live/dead attribute is anything other than "Live". Defaults to False.
        live_dead_attribute (str, optional):
            Column holding the live/dead prediction. Required if filter_dead_trees is set.
            Defaults to None.

    Raises:
        ValueError: If required columns are missing, chips reference trees not in the tree
            predictions file, any tree is missing a reference value, or no trees remain after
            filtering.

    Returns:
        dict: The metrics that were written to the metrics file.
    """
    if filter_dead_trees and not live_dead_attribute:
        raise ValueError(
            "live_dead_attribute must be provided if filter_dead_trees is set"
        )

    trees = gpd.read_file(tree_predictions_file)

    required_columns = ["unique_ID", reference_attribute, prediction_attribute]
    if filter_dead_trees:
        required_columns.append(live_dead_attribute)
    missing_columns = [c for c in required_columns if c not in trees.columns]
    if missing_columns:
        raise ValueError(
            f"Columns {missing_columns} not found in {tree_predictions_file}; "
            f"available columns: {list(trees.columns)}"
        )

    # Every chip should correspond to a matched tree, since the chips were generated from the
    # matched crowns. Predictions for any other chip would be silently discarded when they are
    # aggregated to trees, so this indicates a problem with the input data.
    with open(image_level_predictions_file, "r") as f:
        chip_tree_IDs = {Path(chip_path).stem for chip_path in json.load(f).keys()}
    unmatched_chip_tree_IDs = chip_tree_IDs - set(trees["unique_ID"].astype(str))
    if unmatched_chip_tree_IDs:
        raise ValueError(
            f"[{dataset_id}] Chips were found for {len(unmatched_chip_tree_IDs)} tree IDs which "
            f"are not in the matched trees: {sorted(unmatched_chip_tree_IDs)}"
        )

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
    trees = trees.copy()
    trees[REFERENCE_CLASS] = trees[reference_attribute].astype(str)

    # Remap the reference values to the class names, dropping any that are not in the
    # remapping. This uses the same semantics as reorganize_chips.py from training.
    if class_remap_file:
        with open(class_remap_file, "r") as f:
            class_remapping = {str(k): str(v) for k, v in json.load(f).items()}
        unmapped = ~trees[REFERENCE_CLASS].isin(class_remapping.keys())
        tree_counts["n_dropped_unmapped_class"] = int(unmapped.sum())
        tree_counts["unmapped_reference_values"] = (
            trees.loc[unmapped, REFERENCE_CLASS].value_counts().to_dict()
        )
        trees = trees[~unmapped].copy()
        trees[REFERENCE_CLASS] = trees[REFERENCE_CLASS].map(class_remapping)

    # Drop trees predicted as dead. Anything other than the literal "Live" is dropped, which
    # matches the filtering used in training.
    if filter_dead_trees:
        not_live = trees[live_dead_attribute] != "Live"
        tree_counts["n_dropped_dead"] = int(not_live.sum())
        trees = trees[~not_live]

    # Drop trees which were not observed in any chip and therefore have no prediction
    missing_prediction = trees[prediction_attribute].isna()
    tree_counts["n_dropped_no_prediction"] = int(missing_prediction.sum())
    tree_counts["no_prediction_unique_IDs"] = (
        trees.loc[missing_prediction, "unique_ID"].astype(str).tolist()
    )
    trees = trees[~missing_prediction].copy()
    trees[prediction_attribute] = trees[prediction_attribute].astype(str)

    tree_counts["n_evaluated_trees"] = len(trees)
    print(f"[{dataset_id}] Tree counts: {json.dumps(tree_counts, indent=2)}")
    if len(trees) == 0:
        raise ValueError(f"[{dataset_id}] No trees remain to evaluate after filtering")

    # The reference and predicted classes are both columns of the same rows, so every row is
    # its own match
    trees = trees.reset_index(drop=True)
    indices = trees.index.to_numpy()
    classification_report = compare_field_drone_attributes(
        field_trees=trees,
        drone_trees=trees,
        matched_field_trees_indices=indices,
        matched_drone_trees_indices=indices,
        field_trees_attribute=REFERENCE_CLASS,
        drone_trees_attribute=prediction_attribute,
        categorical=True,
        vis_savefile=confusion_matrix_file,
    )
    print(
        f"[{dataset_id}] Classification report: "
        f"{json.dumps(classification_report, indent=2, default=str)}"
    )

    metrics = {
        "dataset_id": dataset_id,
        "reference_attribute": reference_attribute,
        "class_remap_file": str(class_remap_file) if class_remap_file else "",
        "filter_dead_trees": filter_dead_trees,
        "tree_counts": tree_counts,
        "classification_report": classification_report,
    }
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
        "--image-level-predictions-file",
        type=Path,
        required=True,
        help="JSON file whose keys are chip paths named by tree unique_ID.",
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
        "--class-remap-file",
        type=Path,
        help="JSON file mapping reference values to class names. Unmapped trees are dropped.",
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

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    score_classified_trees(**vars(args))
