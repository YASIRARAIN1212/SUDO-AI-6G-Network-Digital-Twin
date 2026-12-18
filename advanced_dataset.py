
import sionna.rt as rt
import numpy as np
import csv

from pathlib import Path
from itertools import combinations, product

# Configuration
output = (
    Path(__file__).parent
    / "advanced_dataset"
)

output.mkdir(exist_ok=True)

locations = [
    (8.5, 21),
    (-65, -50),
    (60, 0)
]

frequencies = [3.5, 28.0]
heights = [40, 50]
power_splits = [0.3, 0.5, 0.7]

total_power_watts = 10

rss_threshold = 10 ** (-11)
sinr_threshold = 1.0

scenarios = list(product(
    combinations(locations, 2),
    heights,
    heights,
    frequencies,
    power_splits
))

total_records = 0

dataset_path = (
    output / "multi_tower_training.csv"
)

# Generate dataset
with open(
    dataset_path,
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "scenario_id",
        "user_x",
        "user_y",
        "user_z",
        "tower1_x",
        "tower1_y",
        "tower1_z",
        "tower2_x",
        "tower2_y",
        "tower2_z",
        "frequency_ghz",
        "tower1_power_dbm",
        "tower2_power_dbm",
        "serving_tower",
        "rss_dbm",
        "sinr_db",
        "joint_coverage"
    ])

    for index, config in enumerate(
        scenarios, 1
    ):

        (
            positions,
            height1,
            height2,
            frequency,
            split
        ) = config

        print(
            f"Running scenario "
            f"{index}/{len(scenarios)}..."
        )

        scene = rt.load_scene(
            rt.scene.munich
        )

        scene.frequency = frequency * 1e9

        scene.bandwidth = 20e6
        scene.temperature = 290

        scene.tx_array = rt.PlanarArray(
            num_rows=1,
            num_cols=1,
            pattern="iso",
            polarization="V"
        )

        scene.rx_array = scene.tx_array

        # Distribute total power
        power1 = 10 * np.log10(
            total_power_watts * split
        ) + 30

        power2 = 10 * np.log10(
            total_power_watts * (1-split)
        ) + 30

        position1 = [
            *positions[0],
            height1
        ]

        position2 = [
            *positions[1],
            height2
        ]

        scene.add(
            rt.Transmitter(
                name="Tower_1",
                position=position1,
                power_dbm=power1
            )
        )

        scene.add(
            rt.Transmitter(
                name="Tower_2",
                position=position2,
                power_dbm=power2
            )
        )

        solver = rt.RadioMapSolver()

        radio_map = solver(
            scene,
            max_depth=5,
            samples_per_tx=250000,
            cell_size=(5, 5),
            center=[0, 0, 1.5],
            size=[400, 400],
            orientation=[0, 0, 0]
        )

        centers = np.asarray(
            radio_map.cell_centers
        ).reshape(-1, 3)

        rss = np.asarray(
            radio_map.rss
        ).reshape(2, -1)

        sinr = np.asarray(
            radio_map.sinr
        ).reshape(2, -1)

        # Strongest serving tower
        serving = np.argmax(rss, axis=0)

        indices = np.arange(len(centers))

        best_rss = rss[
            serving, indices
        ]

        best_sinr = sinr[
            serving, indices
        ]

        # Save every grid record
        for i, point in enumerate(centers):

            signal = best_rss[i]
            quality = best_sinr[i]

            valid_rss = (
                np.isfinite(signal)
                and signal > 0
            )

            valid_sinr = (
                np.isfinite(quality)
                and quality > 0
            )

            rss_dbm = (
                10 * np.log10(signal) + 30
                if valid_rss
                else ""
            )

            sinr_db = (
                10 * np.log10(quality)
                if valid_sinr
                else ""
            )

            covered = int(
                valid_rss
                and valid_sinr
                and signal >= rss_threshold
                and quality >= sinr_threshold
            )

            writer.writerow([
                index,
                *point,
                *position1,
                *position2,
                frequency,
                power1,
                power2,
                int(serving[i] + 1)
                if valid_rss else 0,
                rss_dbm,
                sinr_db,
                covered
            ])

            total_records += 1

        file.flush()

        print(
            f"Scenario {index} completed."
        )

print("\nAdvanced dataset generated!")
print("Total scenarios:", len(scenarios))
print("Total records:", total_records)
print("Saved to:", dataset_path)
