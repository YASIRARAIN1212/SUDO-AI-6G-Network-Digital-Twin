
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import sionna.rt as rt
import matplotlib.pyplot as plt
import time

from pathlib import Path
from itertools import combinations, product

# ==========================================
# 1. CONFIGURATION
# ==========================================

base = Path(__file__).resolve().parent

output = base / "advanced_ai_results"

output.mkdir(exist_ok=True)

frequency = 3.5

locations = [
    (8.5, 21),
    (-65, -50),
    (60, 0)
]

heights = [40, 50]
splits = [0.3, 0.5, 0.7]

# ==========================================
# 2. LOAD ADVANCED AI MODEL
# ==========================================

checkpoint = torch.load(
    base / "advanced_models"
    / "advanced_6g_model.pth",
    map_location="cpu",
    weights_only=True
)

model = nn.Sequential(
    nn.Linear(12, 128),
    nn.ReLU(),
    nn.Linear(128, 128),
    nn.ReLU(),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, 3)
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

mean = np.array(checkpoint["mean"])
std = np.array(checkpoint["std"])

print("Advanced AI model loaded!")

# ==========================================
# 3. LOAD MEASUREMENT GRID
# ==========================================

data = pd.read_csv(
    base / "advanced_dataset"
    / "multi_tower_training.csv"
)

users = data[
    data.scenario_id
    == data.scenario_id.iloc[0]
][
    ["user_x", "user_y", "user_z"]
].to_numpy()

# ==========================================
# 4. AI CANDIDATE SEARCH
# ==========================================

candidates = list(product(
    combinations(locations, 2),
    heights,
    heights,
    splits
))

results = []

start = time.perf_counter()

for index, config in enumerate(
    candidates, 1
):

    positions, h1, h2, split = config

    pos1 = [*positions[0], h1]
    pos2 = [*positions[1], h2]

    power1 = (
        10 * np.log10(10 * split)
        + 30
    )

    power2 = (
        10 * np.log10(10 * (1-split))
        + 30
    )

    inputs = np.column_stack([

        users,

        np.tile([
            *pos1,
            *pos2,
            frequency,
            power1,
            power2
        ], (len(users), 1))

    ])

    inputs = (
        inputs - mean
    ) / std

    with torch.no_grad():

        prediction = model(
            torch.tensor(
                inputs,
                dtype=torch.float32
            )
        )

        prob = torch.sigmoid(
            prediction[:, 0]
        )

    coverage = float(
        (prob >= 0.5)
        .float()
        .mean()
        .item() * 100
    )

    results.append({
        "candidate": index,
        "tower1_x": pos1[0],
        "tower1_y": pos1[1],
        "tower1_z": pos1[2],
        "tower2_x": pos2[0],
        "tower2_y": pos2[1],
        "tower2_z": pos2[2],
        "power_split": split,
        "predicted_coverage": coverage,
        "mean_probability": float(
            prob.mean().item()
        )
    })

ranking = pd.DataFrame(results)

ranking = ranking.sort_values(
    [
        "predicted_coverage",
        "mean_probability"
    ],
    ascending=False
)

ai_time = time.perf_counter() - start

ranking.to_csv(
    output / "ai_ranking.csv",
    index=False
)

print("\nTOP 3 AI CONFIGURATIONS")

print(ranking.head(3))

print(
    f"\nAI ranking time: {ai_time:.2f} seconds"
)

# ==========================================
# 5. SIONNA VERIFICATION FUNCTION
# ==========================================

def validate(pos1, pos2, split):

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

    power1 = (
        10 * np.log10(10 * split)
        + 30
    )

    power2 = (
        10 * np.log10(10 * (1-split))
        + 30
    )

    scene.add(rt.Transmitter(
        name="Tower_1",
        position=pos1,
        power_dbm=power1
    ))

    scene.add(rt.Transmitter(
        name="Tower_2",
        position=pos2,
        power_dbm=power2
    ))

    rm = rt.RadioMapSolver()(
        scene,
        max_depth=5,
        samples_per_tx=10**6,
        cell_size=(5, 5),
        center=[0, 0, 1.5],
        size=[400, 400],
        orientation=[0, 0, 0]
    )

    rss = np.asarray(rm.rss)
    sinr = np.asarray(rm.sinr)

    serving = np.argmax(rss, axis=0)

    best_rss = np.take_along_axis(
        rss,
        serving[None, ...],
        axis=0
    )[0]

    best_sinr = np.take_along_axis(
        sinr,
        serving[None, ...],
        axis=0
    )[0]

    valid = (
        np.isfinite(best_rss)
        & np.isfinite(best_sinr)
        & (best_rss >= 1e-11)
        & (best_sinr >= 1.0)
    )

    return float(valid.mean() * 100), valid

# ==========================================
# 6. VERIFY PREVIOUS BEST NETWORK
# ==========================================

baseline, baseline_map = validate(
    [8.5, 21, 50],
    [-65, -50, 50],
    0.5
)

print(
    f"\nBaseline coverage: {baseline:.2f}%"
)

verified_results = []

best_coverage = baseline

best_map = baseline_map

best_name = "Previous Best"

# ==========================================
# 7. VERIFY TOP THREE AI CANDIDATES
# ==========================================

for rank, (_, row) in enumerate(
    ranking.head(3).iterrows(), 1
):

    pos1 = [
        float(row.tower1_x),
        float(row.tower1_y),
        float(row.tower1_z)
    ]

    pos2 = [
        float(row.tower2_x),
        float(row.tower2_y),
        float(row.tower2_z)
    ]

    coverage, grid = validate(
        pos1,
        pos2,
        float(row.power_split)
    )

    print(
        f"AI Candidate {rank}: "
        f"{coverage:.2f}% verified coverage"
    )

    verified_results.append({
        **row.to_dict(),
        "ai_rank": rank,
        "verified_coverage": coverage,
        "difference_from_baseline":
            coverage - baseline
    })

    if coverage > best_coverage:

        best_coverage = coverage
        best_map = grid

        best_name = f"AI Candidate {rank}"

# ==========================================
# 8. SAVE FINAL OPTIMIZATION RESULTS
# ==========================================

verified = pd.DataFrame(
    verified_results
)

verified.to_csv(
    output / "verified_ranking.csv",
    index=False
)

print("\nFINAL OPTIMIZATION RESULTS")

print("Best configuration:", best_name)

print(f"Baseline: {baseline:.2f}%")

print(f"Best verified: {best_coverage:.2f}%")

print(
    f"Improvement: "
    f"{best_coverage-baseline:.2f} pp"
)

# ==========================================
# 9. COVERAGE MAP COMPARISON
# ==========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 6)
)

axes[0].imshow(
    baseline_map,
    origin="lower",
    cmap="RdYlGn",
    vmin=0,
    vmax=1
)

axes[0].set_title(
    f"Baseline: {baseline:.2f}%"
)

axes[1].imshow(
    best_map,
    origin="lower",
    cmap="RdYlGn",
    vmin=0,
    vmax=1
)

axes[1].set_title(
    f"{best_name}: {best_coverage:.2f}%"
)

plt.tight_layout()

plt.savefig(
    output / "ai_coverage_comparison.png",
    dpi=200
)

plt.show()
