
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json

from pathlib import Path
from copy import deepcopy
from torch.utils.data import (
    DataLoader,
    TensorDataset
)

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

base = Path(__file__).resolve().parent

output = base / "advanced_models"
output.mkdir(exist_ok=True)

data = pd.read_csv(
    base / "advanced_dataset"
    / "multi_tower_training.csv"
)

torch.manual_seed(42)

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Training device:", device)
print("Total records:", len(data))

# ==========================================
# 2. INPUT FEATURES
# ==========================================

features = [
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
    "tower2_power_dbm"
]

# ==========================================
# 3. SPLIT DATA BY SCENARIO
# ==========================================

groups = data["scenario_id"].unique()

rng = np.random.default_rng(42)
rng.shuffle(groups)

train_groups = groups[:50]
val_groups = groups[50:61]
test_groups = groups[61:]

train = data[
    data.scenario_id.isin(train_groups)
]

val = data[
    data.scenario_id.isin(val_groups)
]

test = data[
    data.scenario_id.isin(test_groups)
]

print("Training scenarios:", len(train_groups))
print("Validation scenarios:", len(val_groups))
print("Testing scenarios:", len(test_groups))

# ==========================================
# 4. NORMALIZE TRAINING DATA
# ==========================================

mean = train[features].mean().to_numpy()

std = train[features].std().to_numpy()

std = np.where(
    std < 1e-6,
    1.0,
    std
)

rss_mean = float(train.rss_dbm.mean())
rss_std = max(float(train.rss_dbm.std()), 1e-6)

sinr_mean = float(train.sinr_db.mean())
sinr_std = max(float(train.sinr_db.std()), 1e-6)


def prepare(frame):

    x = (
        frame[features].to_numpy()
        - mean
    ) / std

    coverage = (
        frame.joint_coverage.to_numpy()
    )

    rss_valid = (
        frame.rss_dbm.notna().to_numpy()
    )

    sinr_valid = (
        frame.sinr_db.notna().to_numpy()
    )

    rss = frame.rss_dbm.fillna(
        rss_mean
    ).to_numpy()

    sinr = frame.sinr_db.fillna(
        sinr_mean
    ).to_numpy()

    rss = (
        rss - rss_mean
    ) / rss_std

    sinr = (
        sinr - sinr_mean
    ) / sinr_std

    return TensorDataset(

        torch.tensor(
            x, dtype=torch.float32
        ),

        torch.tensor(
            coverage, dtype=torch.float32
        ),

        torch.tensor(
            rss, dtype=torch.float32
        ),

        torch.tensor(
            sinr, dtype=torch.float32
        ),

        torch.tensor(
            rss_valid, dtype=torch.bool
        ),

        torch.tensor(
            sinr_valid, dtype=torch.bool
        )

    )


train_loader = DataLoader(
    prepare(train),
    batch_size=2048,
    shuffle=True
)

val_loader = DataLoader(
    prepare(val),
    batch_size=2048
)

test_loader = DataLoader(
    prepare(test),
    batch_size=2048
)

# ==========================================
# 5. ADVANCED NEURAL NETWORK
# ==========================================

model = nn.Sequential(
    nn.Linear(12, 128),
    nn.ReLU(),

    nn.Linear(128, 128),
    nn.ReLU(),

    nn.Linear(128, 64),
    nn.ReLU(),

    nn.Linear(64, 3)

).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# ==========================================
# 6. MULTI-TASK LOSS FUNCTION
# ==========================================

def calculate_loss(
    pred,
    coverage,
    rss,
    sinr,
    rss_valid,
    sinr_valid
):

    coverage_loss = (
        F.binary_cross_entropy_with_logits(
            pred[:, 0],
            coverage
        )
    )

    if rss_valid.any():

        rss_loss = F.mse_loss(
            pred[rss_valid, 1],
            rss[rss_valid]
        )

    else:

        rss_loss = pred[:, 1].sum() * 0

    if sinr_valid.any():

        sinr_loss = F.mse_loss(
            pred[sinr_valid, 2],
            sinr[sinr_valid]
        )

    else:

        sinr_loss = pred[:, 2].sum() * 0

    return (
        coverage_loss
        + rss_loss
        + sinr_loss
    )

# ==========================================
# 7. TRAINING AND VALIDATION
# ==========================================

def run_epoch(loader, training):

    model.train(training)

    total_loss = 0
    count = 0

    for batch in loader:

        x, c, r, s, rv, sv = [
            item.to(device)
            for item in batch
        ]

        if training:

            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            pred = model(x)

            loss = calculate_loss(
                pred,
                c,
                r,
                s,
                rv,
                sv
            )

            if training:

                loss.backward()
                optimizer.step()

        total_loss += (
            loss.item() * len(x)
        )

        count += len(x)

    return total_loss / count


epochs = 20

train_losses = []
val_losses = []

best_loss = float("inf")
best_weights = None

for epoch in range(epochs):

    training_loss = run_epoch(
        train_loader,
        True
    )

    validation_loss = run_epoch(
        val_loader,
        False
    )

    train_losses.append(training_loss)

    val_losses.append(validation_loss)

    if validation_loss < best_loss:

        best_loss = validation_loss

        best_weights = deepcopy(
            model.state_dict()
        )

    print(
        f"Epoch {epoch+1}/{epochs} | "
        f"Training: {training_loss:.4f} | "
        f"Validation: {validation_loss:.4f}"
    )

model.load_state_dict(best_weights)

# ==========================================
# 8. TEST ADVANCED AI MODEL
# ==========================================

model.eval()

correct = 0
total = 0

tp = tn = fp = fn = 0

rss_error = 0
sinr_error = 0

rss_count = 0
sinr_count = 0

with torch.no_grad():

    for batch in test_loader:

        x, c, r, s, rv, sv = batch

        pred = model(
            x.to(device)
        ).cpu()

        predicted = (
            torch.sigmoid(pred[:, 0])
            >= 0.5
        )

        actual = c.bool()

        correct += (
            predicted == actual
        ).sum().item()

        tp += (
            predicted & actual
        ).sum().item()

        tn += (
            ~predicted & ~actual
        ).sum().item()

        fp += (
            predicted & ~actual
        ).sum().item()

        fn += (
            ~predicted & actual
        ).sum().item()

        total += len(x)

        rss_error += (
            pred[rv, 1] - r[rv]
        ).abs().sum().item() * rss_std

        sinr_error += (
            pred[sv, 2] - s[sv]
        ).abs().sum().item() * sinr_std

        rss_count += rv.sum().item()
        sinr_count += sv.sum().item()

accuracy = 100 * correct / total

rss_mae = rss_error / max(rss_count, 1)

sinr_mae = sinr_error / max(sinr_count, 1)

balanced_accuracy = (
    50 * (
        tp / (tp + fn)
        + tn / (tn + fp)
    )
    if (tp + fn) and (tn + fp)
    else None
)

print("\nADVANCED AI TEST RESULTS")

print(f"Coverage Accuracy: {accuracy:.2f}%")

print(f"RSS MAE: {rss_mae:.2f} dB")

print(f"SINR MAE: {sinr_mae:.2f} dB")

print("Balanced Accuracy:", balanced_accuracy)

# ==========================================
# 9. SAVE TRAINED MODEL
# ==========================================

model.cpu()

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "features": features,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "rss_mean": rss_mean,
        "rss_std": rss_std,
        "sinr_mean": sinr_mean,
        "sinr_std": sinr_std,
        "coverage_accuracy": accuracy,
        "rss_mae": rss_mae,
        "sinr_mae": sinr_mae
    },

    output / "advanced_6g_model.pth"
)

# Save evaluation report

metrics = {
    "coverage_accuracy": accuracy,
    "balanced_accuracy": balanced_accuracy,
    "rss_mae": rss_mae,
    "sinr_mae": sinr_mae,
    "training_scenarios": [
        int(v) for v in train_groups
    ],
    "validation_scenarios": [
        int(v) for v in val_groups
    ],
    "test_scenarios": [
        int(v) for v in test_groups
    ]
}

with open(
    output / "advanced_metrics.json",
    "w"
) as file:

    json.dump(metrics, file, indent=4)

# ==========================================
# 10. SAVE PERFORMANCE GRAPH
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    range(1, epochs+1),
    train_losses,
    label="Training Loss"
)

plt.plot(
    range(1, epochs+1),
    val_losses,
    label="Validation Loss"
)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.title("Advanced Multi-Tower AI Training")

plt.legend()

plt.tight_layout()

plt.savefig(
    output / "advanced_training.png",
    dpi=200
)

print("\nAdvanced AI model saved!")

plt.show()
