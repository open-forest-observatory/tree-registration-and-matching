import tempfile

import pandas as pd

from tree_registration_and_matching.example_data import simulate_tree_maps
from tree_registration_and_matching.utils import (
    compute_relative_translation,
    translate_by_shift,
)


def test_translate_by_shift(shift_x=1.0, shift_y=-2.0, CRS=3310):
    # Create an example dataset
    # Convert it to a given CRS
    # Shift it a specified amount
    # Compute the shift
    # Check that the roundtrip worked
    example_trees = simulate_tree_maps(CRS=CRS)["obs"]

    shift_file = tempfile.NamedTemporaryFile(suffix=".csv")
    unshifted_trees_file = tempfile.NamedTemporaryFile(suffix=".gpkg")
    shifted_trees_file = tempfile.NamedTemporaryFile(suffix=".gpkg")

    print(unshifted_trees_file)
    example_trees.to_file(unshifted_trees_file.name)

    pd.DataFrame(
        {
            "estimated_shift_x": [shift_x],
            "estimated_shift_y": [shift_y],
            "shift_CRS": [CRS],
        }
    ).to_csv(shift_file)

    translated_trees = translate_by_shift(shift_file, example_trees)
    translated_trees.to_file(shifted_trees_file)

    extracted_shift = compute_relative_translation(
        reference_trees_path=unshifted_trees_file, shifted_trees_path=shifted_trees_file
    )
