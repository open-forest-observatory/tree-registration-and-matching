from pathlib import Path
from typing import Tuple

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import shapely
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, r2_score

from tree_registration_and_matching.constants import (
    DEFAULT_SEARCH_DISTANCE_FUN_INTERCEPT,
    DEFAULT_SEARCH_DISTANCE_FUN_SLOPE,
    DEFAULT_SEARCH_HEIGHT_PROPORTION,
)
from tree_registration_and_matching.utils import cdist


def match_trees_singlestratum(
    field_trees: gpd.GeoDataFrame,
    drone_trees: gpd.GeoDataFrame,
    search_height_proportion: float = DEFAULT_SEARCH_HEIGHT_PROPORTION,
    search_distance_fun_slope: float = DEFAULT_SEARCH_DISTANCE_FUN_SLOPE,
    search_distance_fun_intercept: float = DEFAULT_SEARCH_DISTANCE_FUN_INTERCEPT,
    height_col: str = "height",
) -> Tuple[np.ndarray, np.ndarray]:
    """Match field trees to drone trees one-to-one, greedily pairing the closest valid pairs.

    A pair is valid if the heights and the distance are within the thresholds below. Valid pairs
    are taken in order of increasing distance, skipping any pair where either tree is already
    matched.

    Args:
        field_trees (gpd.GeoDataFrame): The field trees, represented as points
        drone_trees (gpd.GeoDataFrame): The drone trees, represented as points
        search_height_proportion (float, optional):
            Drone trees can only match a field tree if their heights differ by less than this
            proportion of the field tree's height. Defaults to DEFAULT_SEARCH_HEIGHT_PROPORTION.
        search_distance_fun_slope (float, optional):
            Drone trees can only match a field tree within a distance of
            slope * field height + intercept. Defaults to DEFAULT_SEARCH_DISTANCE_FUN_SLOPE.
        search_distance_fun_intercept (float, optional):
            See search_distance_fun_slope. Defaults to DEFAULT_SEARCH_DISTANCE_FUN_INTERCEPT.
        height_col (str, optional):
            The height column in both field_trees and drone_trees. Defaults to "height".

    Returns:
        np.ndarray: indices (index column) of the matched field trees
        np.ndarray: indices (index column) of the matched drone trees
    """
    # A reimplementation of
    # https://github.com/open-forest-observatory/ofo-r/blob/3e3d138ffd99539affb7158979d06fc535bc1066/R/tree-detection-accuracy-assessment.R#L164
    # Compute the pairwise distance matrix (dense, I don't see a way around it)
    field_tree_points_np = shapely.get_coordinates(field_trees.geometry)
    drone_tree_points_np = shapely.get_coordinates(drone_trees.geometry)

    # consider if this order should be switched
    # This looks correct, it seems like the observed trees are vertical
    distance_matrix = cdist(field_tree_points_np, drone_tree_points_np)

    # Expand so the field trees are a tall matrix and the drone trees are a wide one
    field_height = np.expand_dims(field_trees[height_col].to_numpy(), axis=1)
    drone_height = np.expand_dims(drone_trees[height_col].to_numpy(), axis=0)

    # Compute upper and lower height bounds for matches
    min_drone_height = field_height * (1 - search_height_proportion)
    max_drone_height = field_height * (1 + search_height_proportion)
    # Compute max spatial distances for valid matches
    max_dist = field_height * search_distance_fun_slope + search_distance_fun_intercept

    # Compute which matches fit the criteria using broadcasting to get a matrix representation
    above_min_height = drone_height > min_drone_height
    below_max_height = drone_height < max_drone_height
    below_max_matching_dist = distance_matrix < max_dist

    # Compute which matches fit all three criteria
    possible_pairings = np.logical_and.reduce(
        [above_min_height, below_max_height, below_max_matching_dist]
    )

    # Extract the indices of possible pairings
    possible_pairing_field_inds, possible_paring_drone_inds = np.where(
        possible_pairings
    )
    possible_pairing_inds = np.vstack(
        [possible_pairing_field_inds, possible_paring_drone_inds]
    ).T

    # Extract the distances corresponding to the valid matches
    possible_dists = distance_matrix[
        possible_pairing_field_inds, possible_paring_drone_inds
    ]

    # Sort so the paired indices are sorted, corresponding to the smallest distance pair first
    ordered_by_dist = np.argsort(possible_dists)
    possible_pairing_inds = possible_pairing_inds[ordered_by_dist]

    # Compute the most possible pairs, which is the min of num field and drone trees
    max_valid_matches = np.min(distance_matrix.shape)

    # Record the valid mathces
    matched_field_tree_inds = []
    matched_drone_tree_inds = []

    # Iterate over the indices
    for field_ind, drone_ind in possible_pairing_inds:
        # If neither the field or drone tree has already been matched, this is a valid pairing
        if (field_ind not in matched_field_tree_inds) and (
            drone_ind not in matched_drone_tree_inds
        ):
            # Add the matches to the lists
            matched_field_tree_inds.append(field_ind)
            matched_drone_tree_inds.append(drone_ind)

        # Check to see if all possible trees have been matched. Note, the length of matched field
        # and matched drone inds is the same, so we only need to check one.
        if len(matched_field_tree_inds) == max_valid_matches:
            break

    # Extract the index values rather than row indices
    matched_field_tree_original_indices = field_trees.index[
        matched_field_tree_inds
    ].values
    matched_drone_tree_original_indices = drone_trees.index[
        matched_drone_tree_inds
    ].values
    return matched_field_tree_original_indices, matched_drone_tree_original_indices


def obj_mee_matching(
    shifted_field_trees: gpd.GeoDataFrame,
    drone_trees: gpd.GeoDataFrame,
    obs_bounds: gpd.GeoDataFrame,
    min_height: float = 10,
    edge_buffer: float = 5,
    height_column: str = "height",
    return_all_metrics: bool = False,
    search_height_proportion: float = DEFAULT_SEARCH_HEIGHT_PROPORTION,
    search_distance_fun_slope: float = DEFAULT_SEARCH_DISTANCE_FUN_SLOPE,
    search_distance_fun_intercept: float = DEFAULT_SEARCH_DISTANCE_FUN_INTERCEPT,
) -> float:
    """
    Compute the F1 score for how many trees matched.
    Adapted from: https://github.com/open-forest-observatory/ofo-r/blob/3e3d138ffd99539affb7158979d06fc535bc1066/R/tree-map-alignment.R#L138


    Args:
        shifted_field_trees (gpd.GeoDataFrame): The field trees with a candidate shift applied
        drone_trees (gpd.GeoDataFrame): The drone trees
        obs_bounds (gpd.GeoDataFrame): The region that was surveyed, shifted commensurately with the field trees
        min_height (float, optional): Minimum height of field trees to evaluate. Defaults to 10.
        edge_buffer (float, optional): Only score trees this distance from the boundary of the survey region. Defaults to 5.
        height_column (str, optional): What column represents the tree heights. Defaults to "height".
        return_all_metrics (bool, optional): Return a dictionary of metrics as the second return.
        search_height_proportion (float, optional):
            Drone trees can only match a field tree if their heights differ by less than this
            proportion of the field tree's height. Defaults to DEFAULT_SEARCH_HEIGHT_PROPORTION.
        search_distance_fun_slope (float, optional):
            Drone trees can only match a field tree within a distance of
            slope * field height + intercept. Defaults to DEFAULT_SEARCH_DISTANCE_FUN_SLOPE.
        search_distance_fun_intercept (float, optional):
            See search_distance_fun_slope. Defaults to DEFAULT_SEARCH_DISTANCE_FUN_INTERCEPT.
        vis (bool, optional): Should the matching be shown. Defaults to False.
        vis_file (Path, optional): Save the match visualizations to this file. Defaults to None.
        matches_file (Path, optional): Save a geofile of lines representing matches between field and drone trees. Defaults to None.

    Returns:
        float: The F1 score for matching
        dict: (optional): f1, recall, precision, counts for drone/field core/matched
    """
    # Crop to the observation bounds
    shifted_field_trees_cropped = shifted_field_trees.clip(
        obs_bounds.geometry.values[0]
    )
    drone_trees_cropped = drone_trees.clip(obs_bounds.geometry.values[0])

    # Compute the matches between the shifted field points and the drone points
    matched_field_tree_indices, matched_drone_tree_indices = match_trees_singlestratum(
        field_trees=shifted_field_trees_cropped,
        drone_trees=drone_trees_cropped,
        height_col=height_column,
        search_height_proportion=search_height_proportion,
        search_distance_fun_slope=search_distance_fun_slope,
        search_distance_fun_intercept=search_distance_fun_intercept,
    )

    # From the tree inds, we get the number of matches. Now all that's left to do is compute which
    # fraction of those fall within the core area and how many remain

    obs_bounds_core = obs_bounds.geometry.values[0].buffer(-edge_buffer)

    # Crop to the central area to avoid edge effects
    core_field_trees = shifted_field_trees_cropped.clip(obs_bounds_core)
    core_drone_trees = drone_trees_cropped.clip(obs_bounds_core)
    # Remove the short trees
    core_field_trees = core_field_trees[core_field_trees[height_column] >= min_height]
    core_drone_trees = core_drone_trees[core_drone_trees[height_column] >= min_height]

    # Find which of the core trees were matched based on their indices
    field_core_matched = set(matched_field_tree_indices).intersection(
        set(core_field_trees.index)
    )
    drone_core_matched = set(matched_drone_tree_indices).intersection(
        set(core_drone_trees.index)
    )

    # Compute the number of trees
    n_core_field = len(core_field_trees)
    n_core_drone = len(core_drone_trees)
    n_field_matched = len(field_core_matched)
    n_drone_matched = len(drone_core_matched)

    # Compute precision and recall, using only the core trees as the denominator
    recall = n_field_matched / n_core_field if n_core_field > 0 else 0
    precision = n_drone_matched / n_core_drone if n_core_drone > 0 else 0

    # Compute the F1 score, setting to 0 if both precision and recall are 0
    P_plus_R = precision + recall
    F1 = (2 * (precision * recall) / (P_plus_R)) if (P_plus_R) > 0 else 0

    if return_all_metrics:
        # Extract the index column so the un-cropped trees can be matched
        return (
            F1,
            {
                "F1": F1,
                "precision": precision,
                "recall": recall,
                "n_core_field": n_core_field,
                "n_core_drone": n_core_drone,
                "n_field_matched": n_field_matched,
                "n_drone_matched": n_drone_matched,
            },
            matched_field_tree_indices,
            matched_drone_tree_indices,
        )

    return F1


def compare_field_drone_attributes(
    field_trees: gpd.GeoDataFrame,
    drone_trees: gpd.GeoDataFrame,
    matched_field_trees_indices: np.ndarray,
    matched_drone_trees_indices: np.ndarray,
    field_trees_attribute: str,
    drone_trees_attribute: str,
    categorical: bool,
    vis: bool = False,
    vis_savefile: Path = None,
) -> dict:
    """
    Compare and score attributes between field and drone trees. The two dataframes are
    provided separately, with indices showing which ones match. The attributes to score
    from each one are also specified. The scoring style can be either categorical, which
    produces sklearn.metrics.classification_report metrics, or not (continuous), which
    produces R^2, Pearson correlation, and Spearman correlation.

    Args:
        field_trees (gpd.GeoDataFrame):
            A geodataframe of field trees (ground truth) to score against.
        drone_trees (gpd.GeoDataFrame):
            A geodataframe of drone trees (predictions) to score.
        matched_field_trees_indices (np.ndarray):
            The row indices (fed to .loc) within the field trees to match.
        matched_drone_trees_indices (np.ndarray):
            The row indices (fed to .loc) within the drone trees to match. Must be the
            same length as matched_field_trees_indices.
        field_trees_attribute (str): Which field tree attribute to evaluate.
        drone_trees_attribute (str): Which drone tree attribute to evaluate.
        categorical (bool):
            Should the values be treated as categorical or continuous. In the case of
            continous data, the classes to be evaluated will be any in either the
            field or drone data, minus "None", None, and np.nan.
        vis (bool, optional):
            Should a visualization of the comparison be shown to the screen. Defaults
            to False.
        vis_savefile (Path, optional):
            Save a visualization of the comparison to this path. Defaults to None.

    Returns:
        dict:
            A dictionary of metrics where the format is controlled by the 'categorical'
            parameter.
    """
    field_values_to_compare = field_trees.loc[
        matched_field_trees_indices, field_trees_attribute
    ]
    drone_values_to_compare = drone_trees.loc[
        matched_drone_trees_indices, drone_trees_attribute
    ]

    if categorical:
        field_values_to_compare = field_values_to_compare.to_list()
        drone_values_to_compare = drone_values_to_compare.to_list()

        ConfusionMatrixDisplay.from_predictions(
            field_values_to_compare, drone_values_to_compare
        )

        # Compute the labels to evaluate as all values which show up in either predictions or ground
        # truth, minus "None", None, or nan
        labels = set(field_values_to_compare) | set(drone_values_to_compare)
        labels = labels - set(["None", None, np.nan])
        labels = list(labels)

        metrics = classification_report(
            field_values_to_compare,
            drone_values_to_compare,
            labels=labels,
            output_dict=True,
        )
    else:
        metrics = {
            "R2": r2_score(field_values_to_compare, drone_values_to_compare),
            "pearson_r": float(
                pearsonr(field_values_to_compare, drone_values_to_compare).statistic
            ),
            "spearman_r": float(
                spearmanr(field_values_to_compare, drone_values_to_compare).statistic
            ),
        }

        _, ax = plt.subplots()
        ax.scatter(field_values_to_compare, drone_values_to_compare)
        # Plot 1-1 line
        lims = [
            np.min([ax.get_xlim(), ax.get_ylim()]),  # min of both axes
            np.max([ax.get_xlim(), ax.get_ylim()]),  # max of both axes
        ]
        # now plot both limits against eachother
        ax.plot(lims, lims, c="r", zorder=0, label="1:1 line")

        plt.xlabel(f"Field-derived values: {field_trees_attribute}")
        plt.ylabel(f"Drone-derived values: {drone_trees_attribute}")
        plt.legend()

    if vis:
        plt.show()

    if vis_savefile:
        vis_savefile.parent.mkdir(exist_ok=True, parents=True)
        plt.savefig(vis_savefile)

    plt.close()

    return metrics


def compute_fraction_matched(
    field_trees: gpd.GeoDataFrame,
    matched_trees: gpd.GeoDataFrame,
    min_height: float,
    field_height_column: str = "height",
    matched_height_column: str = "height_field",
    bounds: gpd.GeoDataFrame | None = None,
) -> float:
    """Compute the fraction of field trees over a height threshold that were matched.

    Args:
        field_trees (gpd.GeoDataFrame): The field trees that were candidates for matching
        matched_trees (gpd.GeoDataFrame):
            The matched trees, carrying the field-measured height of their matched field tree
        min_height (float): Only consider trees with a field-measured height above this value
        field_height_column (str, optional):
            The height column in field_trees. Defaults to "height".
        matched_height_column (str, optional):
            The field-measured height column in matched_trees. Defaults to "height_field".
        bounds (gpd.GeoDataFrame | None, optional):
            If provided, only consider trees which intersect these bounds. Defaults to None.

    Returns:
        float: The number of matched trees divided by the number of field trees
    """
    field_trees = field_trees[field_trees[field_height_column] > min_height]
    matched_trees = matched_trees[matched_trees[matched_height_column] > min_height]

    if bounds is not None:
        field_trees = field_trees[
            field_trees.intersects(bounds.to_crs(field_trees.crs).union_all())
        ]
        matched_trees = matched_trees[
            matched_trees.intersects(bounds.to_crs(matched_trees.crs).union_all())
        ]

    return len(matched_trees) / len(field_trees)
