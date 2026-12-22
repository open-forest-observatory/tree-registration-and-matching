import argparse
import logging
from pathlib import Path

import geopandas as gpd

from tree_registration_and_matching.constants import (
    DEFAULT_SEARCH_DISTANCE_FUN_INTERCEPT,
    DEFAULT_SEARCH_DISTANCE_FUN_SLOPE,
    DEFAULT_SEARCH_HEIGHT_PROPORTION,
)
from tree_registration_and_matching.add_attributes import match_field_and_drone_trees
from tree_registration_and_matching.eval import compute_fraction_matched
from tree_registration_and_matching.utils import ensure_height_is_present, is_overstory

DEFAULT_MIN_FIELD_HEIGHT = 10.0
DEFAULT_MIN_MATCHED_TREES = 10
DEFAULT_MAX_DECAY_CLASS = 2
DEFAULT_MIN_FRACTION_MATCHED_TREES = None
DEFAULT_FRACTION_MIN_HEIGHT = 15.0


def match_field_attributes_to_drone(
    field_trees_file: Path | str,
    drone_trees_file: Path | str,
    drone_crowns_file: Path | str,
    field_bounds_file: Path | str,
    output_file: Path | str,
    drone_bounds_file: Path | str | None = None,
    min_field_height: float = DEFAULT_MIN_FIELD_HEIGHT,
    min_matched_trees: int = DEFAULT_MIN_MATCHED_TREES,
    max_decay_class: int = DEFAULT_MAX_DECAY_CLASS,
    min_fraction_matched_trees: float | None = DEFAULT_MIN_FRACTION_MATCHED_TREES,
    fraction_min_height: float = DEFAULT_FRACTION_MIN_HEIGHT,
    search_height_proportion: float = DEFAULT_SEARCH_HEIGHT_PROPORTION,
    search_distance_fun_slope: float = DEFAULT_SEARCH_DISTANCE_FUN_SLOPE,
    search_distance_fun_intercept: float = DEFAULT_SEARCH_DISTANCE_FUN_INTERCEPT,
    height_column: str = "height",
):
    """Apply pre- and post-matching business logic which is specific to attributes in
    the OFO catalog

    Args:
        field_trees_file (Path | str):
            Path to the field surveyed trees, represented as points. These data should
            have the following attributes: decay_class, live_dead, height,
            height_allometric, and dbh.
        drone_trees_file (Path | str):
            Path to the drone detected tree tops, represented as points
        drone_crowns_file (Path | str):
            Path to the drone detected tree crowns, represented as polygons. These are
            linked to the tree tops by the treetop_unique_ID which corresponds to the
            tree top unique ID field
        field_bounds_file (Path | str):
            Path to the extent of what was surveyed in the field survey.
        output_file (Path | str):
            Path to write the drone crowns with additional field attributes to.
        drone_bounds_file (Path | str | None):
            Path to the bounds of the drone survey. Only used to determine if a high
            enough fraction matched.
        min_field_height (float, optional):
            The minimum height of trees to be retained after matching. Defaults to 10.0.
        min_matched_trees (int, optional):
            The minimum number of trees that must be matched to write anything out.
            Defaults to 10.
        max_decay_class (int, optional):
            The maximum decay class of trees to be retained. Defaults to 2.
        min_fraction_matched_trees (float | None, optional):
            Fail if fewer than this fraction of live field trees over
            fraction_min_height match a drone tree. If drone_bounds_file is provided,
            first subset to this region. If None, the check is skipped. Defaults to None.
        fraction_min_height (float, optional):
            Evaluate trees over this height to determine if min_fraction_matched_trees
            field trees matched. If drone_bounds_file is provided, first subset to this
            region. Defaults to 15.0.
        search_height_proportion (float, optional):
            Drone trees can only match a field tree if their heights differ by less than
            this proportion of the field tree's height. Defaults to
            DEFAULT_SEARCH_HEIGHT_PROPORTION.
        search_distance_fun_slope (float, optional):
            Drone trees can only match a field tree within a distance of
            slope * field height + intercept. Defaults to
            DEFAULT_SEARCH_DISTANCE_FUN_SLOPE.
        search_distance_fun_intercept (float, optional):
            See search_distance_fun_slope. Defaults to
            DEFAULT_SEARCH_DISTANCE_FUN_INTERCEPT.
        height_column (str, optional):
            The height column in both the field and drone trees. Defaults to "height".

    Raises:
        ValueError: If no trees meet the criteria for matching
        ValueError: If not enough trees are matched
        ValueError: If too small a fraction of field trees are matched
    """
    # Read the files
    field_trees = gpd.read_file(field_trees_file)
    drone_trees = gpd.read_file(drone_trees_file)
    drone_crowns = gpd.read_file(drone_crowns_file)
    field_bounds = gpd.read_file(field_bounds_file)

    logging.info(f"A total of {len(field_trees)} were present")
    # The decay class specifies how severely a dead trees is decaying. At values above decay class 2,
    # it is expected that the stem may be broken. This would cause issues estimating the height from
    # DBH, and likely suggests a tree that will overall not be reconstructed well. Therefore, these
    # trees are dropped prior to matching.
    decay_mask = field_trees.decay_class > max_decay_class
    logging.info(f"Removing {decay_mask.sum()} trees due to decay")
    field_trees = field_trees[~decay_mask].copy()
    # Impute height for as many trees as possible, using other attributes. Any trees for which it is
    # impossible to compute height are dropped.
    field_trees = ensure_height_is_present(field_trees, height_col=height_column)
    # Remove understory trees
    overstory_mask = is_overstory(field_trees, heights_column=height_column)
    logging.info(f"Removing {(~overstory_mask).sum()} trees due to being understory")
    field_trees = field_trees[overstory_mask]

    if len(field_trees) == 0:
        raise ValueError("No field trees retained for matching after all checks.")

    logging.info(
        f"Matching {len(field_trees)} field trees to {len(drone_trees)} drone trees"
    )

    # Perform matching
    # The strategy is to include both short trees and dead trees in matching, and then drop them later.
    # This approach could be reconsidered in the future, in favor of pre-dropping these trees.
    drone_crowns_with_additional_attributes = match_field_and_drone_trees(
        field_trees=field_trees,
        drone_trees=drone_trees,
        drone_crowns=drone_crowns,
        field_perim=field_bounds,
        keep_only_matched_crowns=True,
        search_height_proportion=search_height_proportion,
        search_distance_fun_slope=search_distance_fun_slope,
        search_distance_fun_intercept=search_distance_fun_intercept,
        height_column=height_column,
    )
    logging.info(f"Matched {len(drone_crowns_with_additional_attributes)} trees")

    # Drop any dead trees. Note that there may be classes other than "L" (live) in the output
    # but these are assumed to be live as well.
    drone_crowns_with_additional_attributes = drone_crowns_with_additional_attributes[
        drone_crowns_with_additional_attributes.live_dead != "D"
    ]
    # Drop any crowns that were less than min_field_height tall
    drone_crowns_with_additional_attributes = drone_crowns_with_additional_attributes[
        drone_crowns_with_additional_attributes[f"{height_column}_field"]
        > min_field_height
    ]
    final_n_matched = len(drone_crowns_with_additional_attributes)
    logging.info(f"After filtering all matched trees, {final_n_matched} trees remain")

    if final_n_matched < min_matched_trees:
        raise ValueError(f"Not enough matched trees (only {final_n_matched})")

    # Only do the check if the fraction is provided
    if min_fraction_matched_trees is not None:
        drone_bounds = (
            gpd.read_file(drone_bounds_file) if drone_bounds_file is not None else None
        )
        # Dead trees were dropped from the matched trees, so drop them from the field trees too.
        # Otherwise they would always count as unmatched.
        fraction_matched = compute_fraction_matched(
            field_trees=field_trees[field_trees.live_dead != "D"],
            matched_trees=drone_crowns_with_additional_attributes,
            min_height=fraction_min_height,
            field_height_column=height_column,
            matched_height_column=f"{height_column}_field",
            bounds=drone_bounds,
        )
        logging.info(
            f"{fraction_matched:.2f} of field trees over {fraction_min_height}m matched"
        )
        if fraction_matched < min_fraction_matched_trees:
            raise ValueError(
                f"Only {fraction_matched:.2f} of field trees over {fraction_min_height}m "
                f"matched, below the minimum of {min_fraction_matched_trees}"
            )

    output_file = Path(output_file)
    output_file.parent.mkdir(exist_ok=True, parents=True)
    drone_crowns_with_additional_attributes.to_file(output_file)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Apply pre- and post-matching business logic which is specific to attributes in the OFO catalog"
    )
    parser.add_argument(
        "field_trees_file",
        type=Path,
        help="Path to the field surveyed trees, represented as points",
    )
    parser.add_argument(
        "drone_trees_file",
        type=Path,
        help="Path to the drone detected tree tops, represented as points",
    )
    parser.add_argument(
        "drone_crowns_file",
        type=Path,
        help="Path to the drone detected tree crowns, represented as polygons. These are linked to the tree tops by the treetop_unique_ID",
    )
    parser.add_argument(
        "field_bounds_file",
        type=Path,
        help="Path to the extent of what was surveyed in the field survey",
    )
    parser.add_argument(
        "output_file",
        type=Path,
        help="Path to write the drone crowns with additional field attributes to",
    )
    parser.add_argument(
        "--min-field-height",
        type=float,
        default=DEFAULT_MIN_FIELD_HEIGHT,
        help=f"The minimum height of trees to be considered. Defaults to {DEFAULT_MIN_FIELD_HEIGHT}.",
    )
    parser.add_argument(
        "--min-matched-trees",
        type=int,
        default=DEFAULT_MIN_MATCHED_TREES,
        help=f"The minimum number of trees that must be matched to write anything out. Defaults to {DEFAULT_MIN_MATCHED_TREES}.",
    )
    parser.add_argument(
        "--max-decay-class",
        type=int,
        default=DEFAULT_MAX_DECAY_CLASS,
        help=f"The maximum decay class of trees to be retained. Defaults to {DEFAULT_MAX_DECAY_CLASS}.",
    )
    parser.add_argument(
        "--drone-bounds-file",
        type=Path,
        help="Path to the bounds of the drone survey. Only used to determine if a high enough fraction matched.",
    )
    parser.add_argument(
        "--min-fraction-matched-trees",
        type=float,
        default=DEFAULT_MIN_FRACTION_MATCHED_TREES,
        help=f"Fail if fewer than this fraction of live field trees over --fraction-min-height match a drone tree. Defaults to {DEFAULT_MIN_FRACTION_MATCHED_TREES}.",
    )
    parser.add_argument(
        "--fraction-min-height",
        type=float,
        default=DEFAULT_FRACTION_MIN_HEIGHT,
        help=f"Evaluate trees over this height when computing the fraction matched. Defaults to {DEFAULT_FRACTION_MIN_HEIGHT}.",
    )
    parser.add_argument(
        "--search-height-proportion",
        type=float,
        default=DEFAULT_SEARCH_HEIGHT_PROPORTION,
        help=f"Drone trees can only match a field tree if their heights differ by less than this proportion of the field tree's height. Defaults to {DEFAULT_SEARCH_HEIGHT_PROPORTION}.",
    )
    parser.add_argument(
        "--search-distance-fun-slope",
        type=float,
        default=DEFAULT_SEARCH_DISTANCE_FUN_SLOPE,
        help=f"Drone trees can only match a field tree within a distance of slope * field height + intercept. Defaults to {DEFAULT_SEARCH_DISTANCE_FUN_SLOPE}.",
    )
    parser.add_argument(
        "--search-distance-fun-intercept",
        type=float,
        default=DEFAULT_SEARCH_DISTANCE_FUN_INTERCEPT,
        help=f"See --search-distance-fun-slope. Defaults to {DEFAULT_SEARCH_DISTANCE_FUN_INTERCEPT}.",
    )
    parser.add_argument(
        "--height-column",
        default="height",
        help="The height column in both the field and drone trees. Defaults to 'height'.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    match_field_attributes_to_drone(**vars(args))
