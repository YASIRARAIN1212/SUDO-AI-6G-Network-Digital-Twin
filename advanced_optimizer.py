
import sionna.rt as rt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from itertools import combinations
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

output = (
    Path(__file__).parent
    / "advanced_results"
)

output.mkdir(exist_ok=True)

frequency = 3.5
total_power = 40

rss_threshold = 10 ** ((-80 - 30) / 10)
sinr_threshold = 1.0  # Linear ratio = 0 dB

locations = [
    (8.5, 21),
    (-65, -50),
    (60, 0)
]

heights = [40, 50]

results = []

best_score = -1

# ==========================================
# 2. SIMULATE NETWORK CONFIGURATION
# ==========================================

def simulate(positions, height):

    scene = rt.load_scene(
        rt.scene.munich
    )

    scene.frequency = frequency * 1e9

    # Fixed bandwidth and temperature
    scene.bandwidth = 20e6
    scene.temperature = 290

    scene.tx_array = rt.PlanarArray(
        num_rows=1,
        num_cols=1,
        pattern="iso",
        polarization="V"
    )

    scene.rx_array = scene.tx_array

    # Equal total transmit power
    power = total_power - (
        10 * np.log10(len(positions))
    )

    for i, pos in enumerate(positions):

        tower = rt.Transmitter(
            name=f"Tower_{i+1}",
            position=[
                pos[0],
                pos[1],
                height
            ],
            power_dbm=power
        )

        scene.add(tower)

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

    # Extract RSS and SINR
    rss = np.asarray(radio_map.rss)

    sinr = np.asarray(radio_map.sinr)

    # Associate each grid cell with its
    # strongest received signal tower
    serving = np.argmax(rss, axis=0)

    serving_rss = np.take_along_axis(
        rss,
        serving[None, ...],
        axis=0
    )[0]

    serving_sinr = np.take_along_axis(
        sinr,
        serving[None, ...],
        axis=0
    )[0]

    # Evaluate both conditions
    rss_ok = (
        np.isfinite(serving_rss)
        & (serving_rss >= rss_threshold)
    )

    sinr_ok = (
        ~np.isnan(serving_sinr)
        & (serving_sinr >= sinr_threshold)
        & (serving_rss > 0)
    )

    joint = rss_ok & sinr_ok

    rss_coverage = (
        np.mean(rss_ok) * 100
    )

    sinr_coverage = (
        np.mean(sinr_ok) * 100
    )

    joint_coverage = (
        np.mean(joint) * 100
    )

    return (
        rss_coverage,
        sinr_coverage,
        joint_coverage,
        joint
    )


# ==========================================
# 3. SEARCH MULTIPLE TOWER CONFIGURATIONS
# ==========================================

scenario_id = 0

for positions in combinations(locations, 2):

    for height in heights:

        scenario_id += 1

        print(
            f"Running scenario {scenario_id}/6..."
        )

        (
            rss_score,
            sinr_score,
            joint_score,
            coverage_map

        ) = simulate(
            positions,
            height
        )

        results.append({

            "Scenario": scenario_id,

            "Tower_1": str(positions[0]),

            "Tower_2": str(positions[1]),

            "Height": height,

            "RSS_Coverage": rss_score,

            "SINR_Coverage": sinr_score,

            "Joint_Coverage": joint_score

        })

        print(
            f"RSS Coverage: {rss_score:.2f}%"
        )

        print(
            f"SINR Coverage: {sinr_score:.2f}%"
        )

        print(
            f"Joint Coverage: {joint_score:.2f}%"
        )

        # Save best-performing configuration
        if joint_score > best_score:

            best_score = joint_score

            plt.figure(figsize=(7, 6))

            plt.imshow(
                coverage_map,
                origin="lower",
                cmap="RdYlGn",
                vmin=0,
                vmax=1
            )

            plt.title(
                "Best Joint RSS + SINR Coverage"
            )

            plt.xlabel("X Grid Index")
            plt.ylabel("Y Grid Index")

            plt.colorbar(
                ticks=[0, 1],
                label="Coverage Status"
            )

            plt.savefig(
                output / "best_network.png",
                dpi=200
            )

            plt.close()


# ==========================================
# 4. RANK CONFIGURATIONS
# ==========================================

ranking = pd.DataFrame(results)

ranking = ranking.sort_values(
    "Joint_Coverage",
    ascending=False
)

ranking.to_csv(
    output / "advanced_ranking.csv",
    index=False
)

print("\nBEST NETWORK CONFIGURATION")

print(ranking.iloc[0])

print("\nCOMPLETE RANKING")

print(ranking)


# ==========================================
# 5. COMPARISON GRAPH
# ==========================================

ranking.plot(

    x="Scenario",

    y=[
        "RSS_Coverage",
        "SINR_Coverage",
        "Joint_Coverage"
    ],

    kind="bar",

    figsize=(10, 6),

    color=[
        "royalblue",
        "orange",
        "green"
    ]

)

plt.title(
    "Advanced Multi-Tower Network Optimization"
)

plt.ylabel("Grid Coverage (%)")

plt.xlabel("Scenario")

plt.ylim(0, 100)

plt.tight_layout()

plt.savefig(
    output / "advanced_comparison.png",
    dpi=200
)

print("\nAdvanced optimization completed!")

plt.show()
