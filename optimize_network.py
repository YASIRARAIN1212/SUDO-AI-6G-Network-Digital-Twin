
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import sionna.rt as rt
import matplotlib.pyplot as plt
import json

from pathlib import Path
from itertools import product

# ==========================================
# 1. CONFIGURATION
# ==========================================

base = Path(__file__).resolve().parent
output = base / "optimization"
output.mkdir(exist_ok=True)

frequency = 3.5
power = 40

# ==========================================
# 2. LOAD TRAINED AI MODEL
# ==========================================

checkpoint = torch.load(
    base / "models" / "6g_ai_model.pth",
    map_location="cpu",
    weights_only=True
)

model = nn.Sequential(
    nn.Linear(8, 64),
    nn.ReLU(),
    nn.Linear(64, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 2)
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

mean = np.array(checkpoint["mean"])
std = np.array(checkpoint["std"])

print("AI model loaded successfully!")

# ==========================================
# 3. LOAD RECEIVER GRID
# ==========================================

data = pd.read_csv(
    base / "dataset" / "training_data.csv"
)

first_scenario = data[
    data["scenario_id"] == data["scenario_id"].iloc[0]
]

users = first_scenario[
    ["user_x", "user_y", "user_z"]
].to_numpy()

# ==========================================
# 4. CANDIDATE TOWER LOCATIONS
# ==========================================

locations = [
    [8.5, 21],
    [-65, -50],
    [60, 0]
]

heights = [40, 50]

candidates = list(
    product(locations, heights)
)

results = []

# ==========================================
# 5. AI COVERAGE PREDICTION
# ==========================================

for location, height in candidates:

    tower = [
        location[0],
        location[1],
        height
    ]

    network_parameters = np.tile(
        [
            tower[0],
            tower[1],
            tower[2],
            frequency,
            power
        ],
        (len(users), 1)
    )

    features = np.concatenate(
        [users, network_parameters],
        axis=1
    )

    normalized = (features - mean) / std

    inputs = torch.tensor(
        normalized,
        dtype=torch.float32
    )

    with torch.no_grad():

        prediction = model(inputs)

        probabilities = torch.sigmoid(
            prediction[:, 0]
        )

        coverage = (
            (probabilities >= 0.5)
            .float()
            .mean()
            .item() * 100
        )

    results.append({
        "tower_x": tower[0],
        "tower_y": tower[1],
        "tower_height": tower[2],
        "predicted_coverage": coverage
    })

    print(
        f"Tower {tower} | "
        f"Predicted coverage: {coverage:.2f}%"
    )

# Rank all candidate locations
ranking = pd.DataFrame(results).sort_values(
    "predicted_coverage",
    ascending=False
)

ranking.to_csv(
    output / "candidate_ranking.csv",
    index=False
)

best = ranking.iloc[0]

best_position = [
    float(best["tower_x"]),
    float(best["tower_y"]),
    float(best["tower_height"])
]

print("\nAI RECOMMENDED LOCATION:", best_position)

# ==========================================
# 6. VERIFY USING NVIDIA SIONNA
# ==========================================

def validate(position, filename):

    scene = rt.load_scene(rt.scene.munich)

    scene.frequency = frequency * 1e9

    scene.tx_array = rt.PlanarArray(
        num_rows=1,
        num_cols=1,
        pattern="iso",
        polarization="V"
    )

    scene.rx_array = scene.tx_array

    tower = rt.Transmitter(
        name="Base_Station",
        position=position,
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

    rss = np.asarray(radio_map.rss)[0]

    threshold = 10**((-80 - 30) / 10)

    coverage = np.mean(
        rss >= threshold
    ) * 100

    fig = radio_map.show(
        metric="rss",
        vmin=-100,
        vmax=-30
    )

    fig.savefig(output / filename, dpi=200)
    plt.close(fig)

    return float(coverage)


# ==========================================
# 7. BASELINE VS AI RECOMMENDATION
# ==========================================

baseline_position = [8.5, 21, 40]

before = validate(
    baseline_position,
    "baseline_coverage.png"
)

after = validate(
    best_position,
    "optimized_coverage.png"
)

improvement = after - before

print("\nOPTIMIZATION RESULTS")
print(f"Baseline coverage: {before:.2f}%")
print(f"AI selected coverage: {after:.2f}%")
print(
    f"Difference: {improvement:.2f} "
    "percentage points"
)

# ==========================================
# 8. SAVE OPTIMIZATION REPORT
# ==========================================

summary = {
    "baseline_position": baseline_position,
    "recommended_position": best_position,
    "baseline_coverage": before,
    "optimized_coverage": after,
    "improvement": improvement,
    "frequency_ghz": frequency
}

with open(
    output / "optimization_summary.json",
    "w"
) as file:

    json.dump(summary, file, indent=4)

# ==========================================
# 9. PERFORMANCE COMPARISON GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

bars = plt.bar(
    ["Original Tower", "AI Selected Tower"],
    [before, after],
    color=["orange", "green"]
)

plt.bar_label(bars, fmt="%.2f%%")

plt.ylabel("Grid Coverage (%)")
plt.title("AI-Based Tower Location Optimization")
plt.ylim(0, 110)

plt.savefig(
    output / "optimization_comparison.png",
    dpi=200
)

print("Optimization report saved successfully!")

plt.show()
