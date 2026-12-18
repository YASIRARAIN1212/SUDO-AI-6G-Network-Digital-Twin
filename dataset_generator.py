
import sionna.rt as rt
import numpy as np
import csv
from pathlib import Path
from itertools import product

# Create dataset directory
output = Path(__file__).parent / "dataset"
output.mkdir(exist_ok=True)

dataset_path = output / "training_data.csv"

# Experimental configurations
tower_positions = [
    [8.5, 21],
    [-65, -50],
    [60, 0]
]

frequencies = [3.5, 28.0]
heights = [40, 50]

scenarios = list(
    product(
        tower_positions,
        frequencies,
        heights
    )
)

total_rows = 0

# Create CSV dataset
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
        "tower_x",
        "tower_y",
        "tower_z",
        "frequency_ghz",
        "power_dbm",
        "rss_dbm",
        "has_signal",
        "covered"
    ])

    # Run each simulation scenario
    for index, config in enumerate(scenarios):

        position, frequency, height = config
        scenario_id = index + 1

        print(
            f"Running scenario {scenario_id}"
            f"/{len(scenarios)}..."
        )

        # Load city
        scene = rt.load_scene(rt.scene.munich)

        scene.frequency = frequency * 1e9

        scene.tx_array = rt.PlanarArray(
            num_rows=1,
            num_cols=1,
            pattern="iso",
            polarization="V"
        )

        scene.rx_array = scene.tx_array

        # Configure network tower
        tower = rt.Transmitter(
            name="Base_Station",
            position=[
                position[0],
                position[1],
                height
            ],
            power_dbm=40
        )

        scene.add(tower)

        # Run Sionna simulation
        solver = rt.RadioMapSolver()

        radio_map = solver(
            scene,
            max_depth=5,
            samples_per_tx=10**6,
            cell_size=(5, 5),
            center=[0, 0, 1.5],
            size=[400, 400],
            orientation=[0, 0, 0]
        )

        # Extract receiver coordinates
        centers = np.asarray(
            radio_map.cell_centers
        ).reshape(-1, 3)

        # Extract signal values in watts
        rss = np.asarray(
            radio_map.rss
        )[0].reshape(-1)

        # Save individual grid cell records
        for point, signal in zip(centers, rss):

            has_signal = int(
                np.isfinite(signal) and signal > 0
            )

            if has_signal:

                rss_dbm = (
                    10 * np.log10(signal) + 30
                )

                covered = int(rss_dbm >= -80)

            else:

                rss_dbm = ""
                covered = 0

            writer.writerow([
                scenario_id,
                point[0],
                point[1],
                point[2],
                position[0],
                position[1],
                height,
                frequency,
                40,
                rss_dbm,
                has_signal,
                covered
            ])

            total_rows += 1

        file.flush()

        print(
            f"Scenario {scenario_id} completed."
        )

print("\nDataset generation successful!")
print("Total records:", total_rows)
print("Dataset saved:", dataset_path)
