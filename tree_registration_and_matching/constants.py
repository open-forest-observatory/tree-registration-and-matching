from pathlib import Path

import pyproj

LAT_LON_CRS = pyproj.CRS.from_epsg(4326)

DATA_DIR = Path(Path(__file__).parent, "..", "data").resolve()

# Default parameters for matching field trees to drone trees (eval.match_trees_singlestratum)
DEFAULT_SEARCH_HEIGHT_PROPORTION = 0.2
DEFAULT_SEARCH_DISTANCE_FUN_SLOPE = 0.1
DEFAULT_SEARCH_DISTANCE_FUN_INTERCEPT = 1.0
