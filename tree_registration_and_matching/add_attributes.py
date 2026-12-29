import geopandas as gpd
import numpy as np
import pandas as pd

from tree_registration_and_matching.constants import (
    DEFAULT_SEARCH_DISTANCE_FUN_INTERCEPT,
    DEFAULT_SEARCH_DISTANCE_FUN_SLOPE,
    DEFAULT_SEARCH_HEIGHT_PROPORTION,
)
from tree_registration_and_matching.eval import match_trees_singlestratum
from tree_registration_and_matching.utils import ensure_projected_CRS


def match_field_and_drone_trees(
    field_trees: gpd.GeoDataFrame,
    drone_trees: gpd.GeoDataFrame,
    drone_crowns: gpd.GeoDataFrame,
    field_perim: gpd.GeoDataFrame,
    field_buffer_dist: float = 10.0,
    keep_only_matched_crowns: bool = False,
    search_height_proportion: float = DEFAULT_SEARCH_HEIGHT_PROPORTION,
    search_distance_fun_slope: float = DEFAULT_SEARCH_DISTANCE_FUN_SLOPE,
    search_distance_fun_intercept: float = DEFAULT_SEARCH_DISTANCE_FUN_INTERCEPT,
    height_column: str = "height",
) -> gpd.GeoDataFrame:
    """
    Add information from the field points to the drone crowns, using the corresponding tree tops
    to link the two.

    Args:
        field_trees (gpd.GeoDataFrame): The field surveyed trees
        drone_trees (gpd.GeoDataFrame): The detected tree tops
        drone_crowns (gpd.GeoDataFrame): The detected crowns
        field_perim (gpd.GeoDataFrame): GeoDataFrame with a single polygon geometry representing the surveyed area corresponding
        field_buffer_dist (float, optional): Consider matching to drone trees within this distance of the field trees. Defaults to 10.0.
        keep_only_matched_crowns (bool, optional): Whether to keep only the crowns that have matched field trees. Defaults to False.
        search_height_proportion (float, optional):
            Drone trees can only match a field tree if their heights differ by less than this
            proportion of the field tree's height. Defaults to DEFAULT_SEARCH_HEIGHT_PROPORTION.
        search_distance_fun_slope (float, optional):
            Drone trees can only match a field tree within a distance of
            slope * field height + intercept. Defaults to DEFAULT_SEARCH_DISTANCE_FUN_SLOPE.
        search_distance_fun_intercept (float, optional):
            See search_distance_fun_slope. Defaults to DEFAULT_SEARCH_DISTANCE_FUN_INTERCEPT.
        height_column (str, optional):
            The height column in both field_trees and drone_trees. Defaults to "height".

    Returns:
        gpd.GeoDataFrame: Drone crowns with additional attributes from the field survey
    """
    original_drone_CRS = drone_crowns.crs

    # Ensure they are all in the same projected CRS
    field_trees = ensure_projected_CRS(field_trees)
    drone_trees = drone_trees.to_crs(field_trees.crs)
    drone_crowns = drone_crowns.to_crs(field_trees.crs)
    field_perim = field_perim.to_crs(field_trees.crs)

    # Get the buffered perimiter
    perim_buff = field_perim.buffer(field_buffer_dist).geometry.values[0]

    # Consider within vs intersects or other options
    drone_trees = drone_trees[drone_trees.within(perim_buff)]
    drone_trees.index = np.arange(len(drone_trees))

    # Maybe filter some of the short trees
    # Compute the full distance matrix or at least the top n matches
    matched_field_tree_inds, matched_drone_tree_inds = match_trees_singlestratum(
        field_trees=field_trees,
        drone_trees=drone_trees,
        search_height_proportion=search_height_proportion,
        search_distance_fun_slope=search_distance_fun_slope,
        search_distance_fun_intercept=search_distance_fun_intercept,
        height_col=height_column,
    )

    # Compute field trees that were matched. Take a copy to avoid a warning about modifying a
    # a view.
    matched_field_trees = field_trees.loc[matched_field_tree_inds].copy()
    # Drop the geometry from the field trees since we don't want to keep it
    matched_field_trees.drop("geometry", axis=1, inplace=True)
    # Compute the "unique_ID" for matched drone trees. This is a crosswalk with the
    # "treetop_unique_ID" field in the crown polygons
    drone_tree_unique_IDs = drone_trees.loc[
        matched_drone_tree_inds
    ].unique_ID.to_numpy()
    # These two variables, matched_field_trees and drone_tree_unique_IDs, are now ordered in the same way
    # This means corresponding rows should be paired. Effectively, we could add the
    # drone_tree_unique_ID as a column of the field trees and then merge based on that. But we don't
    # want to modify the dataframe, so it's just provided for the `merge` step.

    # Determine which rows to retain, only the matched ones or all drone crowns.
    how = "inner" if keep_only_matched_crowns else "left"

    # Transfer the attributes to the drone trees.
    drone_crowns_with_additional_attributes = pd.merge(
        left=drone_crowns,
        right=matched_field_trees,
        left_on="treetop_unique_ID",
        right_on=drone_tree_unique_IDs,
        how=how,
        suffixes=(
            "_drone",
            "_field",
        ),  # Append these suffixes in cases of name collisions
    )

    return drone_crowns_with_additional_attributes.to_crs(original_drone_CRS)
