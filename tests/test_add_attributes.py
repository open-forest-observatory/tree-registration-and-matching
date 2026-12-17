import geopandas as gpd
from shapely.geometry import Point, box

from tree_registration_and_matching.add_attributes import match_field_and_drone_trees

# Mirrors the structure of data/matching-example: UTM 10N data, zero-padded string IDs, and crowns
# linked to their tree tops by treetop_unique_ID (which differs from the crown's own unique_ID).
CRS = 32610
X0, Y0 = 500000, 5300000


def points(xy):
    return [Point(X0 + x, Y0 + y) for x, y in xy]


def test_match_field_and_drone_trees():
    """Field attributes are transferred to the crowns of the matching drone trees."""
    # Index labels are not contiguous, as is the case after the entrypoint filters field trees.
    # These labels exceed the number of rows, so treating them as positions would fail.
    field_trees = gpd.GeoDataFrame(
        {
            "height": [15.0, 20.0, 25.0],
            "species_code": ["PICO", "PIPO", "PSME"],
            "contributor_tree_id": ["i5", "i12", "i20"],
        },
        geometry=points([(0, 0), (10, 0), (0, 10)]),
        index=[5, 12, 20],
        crs=CRS,
    )
    # Each of the first three tree tops is close in location and height to one field tree. The
    # fourth is too far from any field tree to match, and the fifth is outside the field plot.
    drone_trees = gpd.GeoDataFrame(
        {
            "height": [15.5, 19.0, 26.0, 18.0, 20.0],
            "unique_ID": ["00001", "00002", "00003", "00004", "00005"],
        },
        geometry=points([(0.5, 0), (10, 0.5), (0.5, 10.5), (10, 10), (100, 100)]),
        crs=CRS,
    )
    drone_crowns = gpd.GeoDataFrame(
        {
            "treetop_unique_ID": drone_trees["unique_ID"],
            "unique_ID": ["00011", "00012", "00013", "00014", "00015"],
            "height": drone_trees["height"],
        },
        geometry=drone_trees.buffer(2),
        crs=CRS,
    )
    field_perim = gpd.GeoDataFrame(
        geometry=[box(X0 - 5, Y0 - 5, X0 + 15, Y0 + 15)], crs=CRS
    )

    crowns = match_field_and_drone_trees(
        field_trees=field_trees,
        drone_trees=drone_trees,
        drone_crowns=drone_crowns,
        field_perim=field_perim,
    )

    # All crowns are retained, and only the matched ones have field attributes
    crowns = crowns.sort_values("treetop_unique_ID")
    assert crowns["species_code"].fillna("").tolist() == [
        "PICO",
        "PIPO",
        "PSME",
        "",
        "",
    ]
    # Colliding column names are suffixed
    assert {"height_drone", "height_field"} <= set(crowns.columns)
    assert crowns.crs == drone_crowns.crs


def test_match_field_and_drone_trees_keep_only_matched():
    """Only crowns with a matched field tree are kept when requested."""
    field_trees = gpd.GeoDataFrame(
        {"height": [15.0], "species_code": ["PICO"]},
        geometry=points([(0, 0)]),
        index=[7],
        crs=CRS,
    )
    drone_trees = gpd.GeoDataFrame(
        {"height": [15.5, 18.0], "unique_ID": ["00001", "00002"]},
        geometry=points([(0.5, 0), (10, 10)]),
        crs=CRS,
    )
    drone_crowns = gpd.GeoDataFrame(
        {
            "treetop_unique_ID": drone_trees["unique_ID"],
            "unique_ID": ["00011", "00012"],
        },
        geometry=drone_trees.buffer(2),
        crs=CRS,
    )
    field_perim = gpd.GeoDataFrame(
        geometry=[box(X0 - 5, Y0 - 5, X0 + 15, Y0 + 15)], crs=CRS
    )

    crowns = match_field_and_drone_trees(
        field_trees=field_trees,
        drone_trees=drone_trees,
        drone_crowns=drone_crowns,
        field_perim=field_perim,
        keep_only_matched_crowns=True,
    )

    assert crowns["treetop_unique_ID"].tolist() == ["00001"]
    assert crowns["species_code"].tolist() == ["PICO"]
