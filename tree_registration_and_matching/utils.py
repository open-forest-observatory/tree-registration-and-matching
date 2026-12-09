import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import shapely

from tree_registration_and_matching.constants import LAT_LON_CRS


def get_projected_CRS(lat, lon, assume_western_hem=True):
    if assume_western_hem and lon > 0:
        lon = -lon
    # https://gis.stackexchange.com/questions/190198/how-to-get-appropriate-crs-for-a-position-specified-in-lat-lon-coordinates
    epgs_code = 32700 - round((45 + lat) / 90) * 100 + round((183 + lon) / 6)
    crs = pyproj.CRS.from_epsg(epgs_code)
    return crs


def ensure_projected_CRS(geodata: gpd.GeoDataFrame):
    """Returns a projected geodataframe from the provided geodataframe by converting it to
    ESPG:4326 (if not already) and determining the projected CRS from the point
    coordinates.
    Args:
        geodata (gpd.GeoDataGrame): Original geodataframe that is potentially unprojected
    Returns:
        gpd.GeoDataGrame: projected geodataframe
    """
    # If empty or CRS is projected return immediately
    if len(geodata) == 0 or geodata.crs.is_projected:
        return geodata

    # If CRS is geographic and not long-lat, convert it to long-lat
    if geodata.crs.is_geographic and geodata.crs != LAT_LON_CRS:
        geodata = geodata.to_crs(LAT_LON_CRS)

    # Convert geographic long-lat CRS to projected CRS
    point = geodata["geometry"].iloc[0].centroid
    geometric_crs = get_projected_CRS(lon=point.x, lat=point.y)
    return geodata.to_crs(geometric_crs)


# Taken from here:
# https://stackoverflow.com/questions/6430091/efficient-distance-calculation-between-n-points-and-a-reference-in-numpy-scipy
# This is drop-in replacement for scipy.cdist
def cdist(x, y):
    """
    Compute pair-wise distances between points in x and y.

    Parameters:
        x (ndarray): Numpy array of shape (n_samples_x, n_features).
        y (ndarray): Numpy array of shape (n_samples_y, n_features).

    Returns:
        ndarray: Numpy array of shape (n_samples_x, n_samples_y) containing
        the pair-wise distances between points in x and y.
    """
    # Reshape x and y to enable broadcasting
    x_reshaped = x[:, np.newaxis, :]  # Shape: (n_samples_x, 1, n_features)
    y_reshaped = y[np.newaxis, :, :]  # Shape: (1, n_samples_y, n_features)

    # Compute pair-wise distances using Euclidean distance formula
    pairwise_distances = np.sqrt(np.sum((x_reshaped - y_reshaped) ** 2, axis=2))

    return pairwise_distances


def translate_by_shift(
    shift_file: Path | str, geodata: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Shift geospatial by the amount specified in a shift file

    Args:
        shift_file (Path | str):
            Path to a shift file (.csv, one row) produced by the registration algorithm, containing
            at least estimated_shift_x, estimated_shift_y, shift_CRS columns.
        geodata (gpd.GeoDataFrame): data to shift

    Returns:
        gpd.GeoDataFrame: The shifted input data
    """
    original_CRS = geodata.crs

    shift = pd.read_csv(shift_file)

    if len(shift) != 1:
        raise ValueError(
            f"The shift file should contain 1 line but instead contains {len(shift)}"
        )
    # Extract the shift definition
    estimated_shift_x = shift.estimated_shift_x.iloc[0]
    estimated_shift_y = shift.estimated_shift_y.iloc[0]
    shift_crs = shift.shift_CRS.iloc[0]

    # Copy and convert to the CRS which is required for translation
    # The next step is the one which would edit it
    geodata = geodata.copy().to_crs(shift_crs)

    # Apply the translation
    geodata.geometry = geodata.geometry.translate(
        xoff=estimated_shift_x, yoff=estimated_shift_y
    )

    # Convert back to the original CRS
    return geodata.to_crs(original_CRS)


def compute_relative_translation(
    reference_trees_path: Path | str,
    shifted_trees_path: Path | str,
    id_column: str | None = None,
    tolerance: float = 0.05,
) -> pd.DataFrame:
    """Recover the rigid (x, y) translation that maps the reference trees onto the shifted trees.

    Trees are paired by matching values in `id_column`, or by the file's feature ID (e.g. the
    GeoPackage fid) if `id_column` is None. The shifted trees may be a subset of the reference
    trees.

    Pairing by feature ID assumes the shifted file was produced by editing (or re-saving in the
    same row order) the reference file, so that a feature ID refers to the same tree in both.

    Args:
        reference_trees_path (Path | str): Path to the original (unshifted) trees
        shifted_trees_path (Path | str): Path to the trees after a translation was applied
        id_column (str | None, optional):
            Column present in both files that uniquely identifies trees. If None, trees are paired
            by feature ID. Defaults to None.
        tolerance (float, optional):
            Every tree's displacement must be within this distance (meters) of the estimated
            shift. Defaults to 0.05.

    Raises:
        ValueError: If inputs are empty, IDs are missing or not unique, or the displacements are
            not consistent with a single translation (any tree's residual is not less than
            `tolerance`).

    Returns:
        pd.DataFrame: One row with estimated_shift_x, estimated_shift_y, shift_CRS, n_shift_trees,
            and max_residual columns, matching the format consumed by `translate_by_shift`.
    """
    # Read files and convert to a shared projected CRS so the shift is in meters
    read_kwargs = {"fid_as_index": True} if id_column is None else {}
    reference_trees = ensure_projected_CRS(
        gpd.read_file(reference_trees_path, **read_kwargs)
    )
    shifted_trees = gpd.read_file(shifted_trees_path, **read_kwargs).to_crs(
        reference_trees.crs
    )

    if id_column is None:
        # Expose the feature ID (read in as the index) as a column so it's handled like any other ID
        id_column = "_feature_id"
        reference_trees = reference_trees.rename_axis(id_column).reset_index()
        shifted_trees = shifted_trees.rename_axis(id_column).reset_index()

    if len(reference_trees) == 0 or len(shifted_trees) == 0:
        raise ValueError("Both the reference and shifted trees must be non-empty")

    for name, df in (("reference", reference_trees), ("shifted", shifted_trees)):
        if id_column not in df.columns:
            raise ValueError(f"'{id_column}' is not a column of the {name} trees")
        if not df[id_column].is_unique:
            raise ValueError(f"'{id_column}' is not unique in the {name} trees")

    # Pair trees by ID. The shifted trees may be a subset of the reference ones. Centroids are used
    # so polygons (e.g. crowns) are also supported.
    shifted_points = shifted_trees.set_index(id_column).centroid
    reference_points = reference_trees.set_index(id_column).centroid.reindex(
        shifted_points.index
    )
    if reference_points.isna().any():
        raise ValueError(
            f"{reference_points.isna().sum()} shifted trees have no matching '{id_column}' in "
            "the reference trees"
        )

    # Average the per-tree displacements and require every tree to be within the tolerance
    displacements = (
        shifted_points.get_coordinates().to_numpy()
        - reference_points.get_coordinates().to_numpy()
    )
    shift = displacements.mean(axis=0)
    residuals = np.linalg.norm(displacements - shift, axis=1)
    if residuals.max() >= tolerance:
        raise ValueError(
            f"{np.sum(residuals >= tolerance)} of {len(residuals)} shifted trees have a residual "
            f"of at least {tolerance}m from the estimated shift ({shift[0]:.3f}, {shift[1]:.3f}). "
            f"The max residual is {residuals.max():.3f}m."
        )

    # Return in the same format that is produced by other methods
    return pd.DataFrame(
        [
            {
                "estimated_shift_x": shift[0],
                "estimated_shift_y": shift[1],
                "shift_CRS": reference_trees.crs,
                "n_shift_trees": len(residuals),
                "max_residual": residuals.max(),
            }
        ]
    )


def ensure_height_is_present(
    ground_reference_trees: gpd.GeoDataFrame, height_col: str = "height"
) -> gpd.GeoDataFrame:
    """
    Ensure that every row has a height attribute with the following proceedure:
    * If height is present, this is used
    * Then, fill in with allometric height derived from DBH
    * Finally, drop any trees without a height

    Args:
        ground_reference_trees (gpd.GeoDataFrame): The trees to add height to
        height_col (str): Which column represents the height. Defaults to "height".

    Returns:
        gpd.GeoDataFrame: The ground reference trees with every row having the height attributes
    """
    # TODO Previously, the first step was to rely on the 'height_allometric' field as the first
    # source of imputation. As of 11/23/2026, this field is not valid and the only provided value
    # 1.0, which is erronous.

    # For any trees missing height values that have DBH, use an allometric equation to compute
    # the height
    nan_height = ground_reference_trees[height_col].isna()
    # These parameters were fit on paired height, DBH data from Western conifers dataset.
    allometric_height_func = lambda x: 1.3 + np.exp(
        -0.3136489123372108 + 0.84623571 * np.log(x)
    )
    # Compute the allometric height and assign it
    allometric_height = allometric_height_func(
        ground_reference_trees[nan_height].dbh.to_numpy()
    )
    ground_reference_trees.loc[nan_height, height_col] = allometric_height

    # Filter out any trees that still don't have height
    ground_reference_trees = ground_reference_trees[
        ~ground_reference_trees[height_col].isna()
    ]

    return ground_reference_trees


def is_overstory(tree_dataset: gpd.GeoDataFrame, heights_column="height"):
    """
    Compute which trees are in the overstory based on heights and locations
    https://github.com/open-forest-observatory/ofo-itd-crossmapping/blob/1c35bb20f31013527c35bc56ab7bf5ef5ab1aa72/workflow/30_evaluate-predicted-trees.R#L90

    Args:
        tree_dataset (gpd.GeoDataFrame): The trees represented as points with a height column

    Returns:
        np.array: binary array representing which trees are overstory
    """
    # If no trees are present, return an empty index
    if len(tree_dataset) == 0:
        return np.array([], dtype=bool)

    # Ensure that the dataset is projected, which implies the units are meters
    tree_dataset = ensure_projected_CRS(tree_dataset).copy()

    # Extract heights
    heights = tree_dataset[heights_column].values

    # Compute the difference in heights between different trees. This is the j axis minus the one on
    # the i axis
    height_diffs = heights[np.newaxis, :] - heights[:, np.newaxis]

    # Get a numpy array of coordinates
    tree_points = shapely.get_coordinates(tree_dataset.geometry)

    # Compute the distances between each tree
    dists = cdist(tree_points, tree_points)

    # Compute the threshold distance for tree based on the difference in height
    dist_threshold = height_diffs * 0.1 + 1

    # Is the tree on the i axis within the threshold distance
    is_within_threshold = dists < dist_threshold

    # Is the tree on the i axis shorter than the one on the j axis
    is_shorter = height_diffs > 0

    # Are both conditions met
    shorter_and_under_threshold = np.logical_and(is_within_threshold, is_shorter)

    # Is the tree not occluded by any other trees
    is_overstory = np.logical_not(np.any(shorter_and_under_threshold, axis=1))

    return is_overstory


def remap_classes(
    trees: gpd.GeoDataFrame, class_column: str, class_remapping: dict
) -> gpd.GeoDataFrame:
    """Remap the values of a class column, dropping trees whose value is not in the remapping.

    Args:
        trees (gpd.GeoDataFrame): The trees to remap
        class_column (str): The column containing the class values to remap
        class_remapping (dict): Mapping from the original class values to the new ones

    Returns:
        gpd.GeoDataFrame: The trees with a mapped value, with the class column remapped
    """
    trees = trees[trees[class_column].isin(class_remapping.keys())].copy()
    trees[class_column] = trees[class_column].map(class_remapping)
    return trees


def remap_classes_from_file(
    trees: gpd.GeoDataFrame, class_column: str, class_remap_file: Path
) -> tuple[gpd.GeoDataFrame, dict]:
    """Remap a class column using a JSON mapping file, dropping trees with unmapped values.

    Args:
        trees (gpd.GeoDataFrame): The trees to remap
        class_column (str): The column containing string class values to remap
        class_remap_file (Path): JSON file mapping the original class values to the new ones

    Returns:
        gpd.GeoDataFrame: The trees with a mapped value, with the class column remapped
        dict: The number of dropped trees for each unmapped class value
    """
    with open(class_remap_file, "r") as f:
        class_remapping = {str(k): str(v) for k, v in json.load(f).items()}
    mapped_trees = remap_classes(trees, class_column, class_remapping)
    unmapped = ~trees.index.isin(mapped_trees.index)
    unmapped_values = trees.loc[unmapped, class_column].value_counts().to_dict()
    return mapped_trees, unmapped_values


def drop_dead_trees(
    trees: gpd.GeoDataFrame, live_dead_column: str, live_value: str = "Live"
) -> gpd.GeoDataFrame:
    """Drop trees that are not live. Any value other than live_value is treated as dead.

    Args:
        trees (gpd.GeoDataFrame): The trees to filter
        live_dead_column (str): The column containing the live/dead status
        live_value (str, optional): The value indicating a live tree. Defaults to "Live".

    Returns:
        gpd.GeoDataFrame: Only the live trees
    """
    return trees[trees[live_dead_column] == live_value]
