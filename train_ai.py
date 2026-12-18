
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from copy import deepcopy
from torch.utils.data import DataLoader, TensorDataset

# ==========================================
# 1. LOAD DATASET
# ==========================================

base = Path(__file__).resolve().parent
output = base / "models"
output.mkdir(exist_ok=True)

data = pd.read_csv(
    base / "dataset" / "training_data.csv"
)

torch.manual_seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", device)

# ==========================================
# 2. SELECT INPUT FEATURES
# ==========================================

features = [
    "user_x",
    "user_y",
    "user_z",
    "tower_x",
    "tower_y",
    "tower_z",
    "frequency_ghz",
    "power_dbm"
]

# Split entire scenarios, not random rows
groups = data["scenario_id"].unique()

rng = np.random.default_rng(42)
rng.shuffle(groups)

train_groups = groups[:8]
val_groups = groups[8:10]
test_groups = groups[10:]

train = data[
    data["scenario_id"].isin(train_groups)
]

val = data[
    data["scenario_id"].isin(val_groups)
]

test = data[
    data["scenario_id"].isin(test_groups)
]

# Normalize using training data only
mean = train[features].mean().to_numpy()

std = train[features].std().to_numpy()
std = np.where(std < 1e-6, 1.0, std)

rss_mean = float(train["rss_dbm"].mean())
rss_std = max(
    float(train["rss_dbm"].std()), 1e-6
)


def prepare(frame):

    x = (
        frame[features].to_numpy() - mean
    ) / std

    coverage = frame["covered"].to_numpy()

    valid = frame["rss_dbm"].notna().to_numpy()

    rss = frame["rss_dbm"].fillna(
        rss_mean
    ).to_numpy()

    rss = (rss - rss_mean) / rss_std

    return TensorDataset(
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(
            coverage, dtype=torch.float32
        ),
        torch.tensor(rss, dtype=torch.float32),
        torch.tensor(valid, dtype=torch.bool)
    )


train_loader = DataLoader(
    prepare(train),
    batch_size=512,
    shuffle=True
)

val_loader = DataLoader(
    prepare(val),
    batch_size=512
)

test_loader = DataLoader(
    prepare(test),
    batch_size=512
)

# ==========================================
# 3. CREATE NEURAL NETWORK
# ==========================================

model = nn.Sequential(
    nn.Linear(8, 64),
    nn.ReLU(),
    nn.Linear(64, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 2)
).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


def calculate_loss(pred, coverage, rss, valid):

    coverage_loss = (
        F.binary_cross_entropy_with_logits(
            pred[:, 0],
            coverage
        )
    )

    if valid.any():

        signal_loss = F.mse_loss(
            pred[valid, 1],
            rss[valid]
        )

    else:
        signal_loss = pred[:, 1].sum() * 0

    return coverage_loss + signal_loss


def run_epoch(loader, training):

    model.train(training)

    total_loss = 0
    count = 0

    for x, coverage, rss, valid in loader:

        x = x.to(device)
        coverage = coverage.to(device)
        rss = rss.to(device)
        valid = valid.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            pred = model(x)

            loss = calculate_loss(
                pred, coverage, rss, valid
            )

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * len(x)
        count += len(x)

    return total_loss / count


# ==========================================
# 4. TRAIN THE AI MODEL
# ==========================================

train_losses = []
val_losses = []

best_loss = float("inf")
best_weights = None

for epoch in range(30):

    training_loss = run_epoch(
        train_loader, True
    )

    validation_loss = run_epoch(
        val_loader, False
    )

    train_losses.append(training_loss)
    val_losses.append(validation_loss)

    if validation_loss < best_loss:

        best_loss = validation_loss

        best_weights = deepcopy(
            model.state_dict()
        )

    print(
        f"Epoch {epoch+1}/30 | "
        f"Train: {training_loss:.4f} | "
        f"Validation: {validation_loss:.4f}"
    )

model.load_state_dict(best_weights)

# ==========================================
# 5. TEST THE AI MODEL
# ==========================================

model.eval()

correct = 0
total = 0
absolute_error = 0
valid_count = 0

with torch.no_grad():

    for x, coverage, rss, valid in test_loader:

        pred = model(x.to(device)).cpu()

        predicted_coverage = (
            torch.sigmoid(pred[:, 0]) >= 0.5
        )

        correct += (
            predicted_coverage == coverage.bool()
        ).sum().item()

        total += len(x)

        error = (
            pred[valid, 1] - rss[valid]
        ).abs() * rss_std

        absolute_error += error.sum().item()
        valid_count += valid.sum().item()

accuracy = 100 * correct / total

mae = (
    absolute_error / valid_count
    if valid_count else float("nan")
)

print("\nAI TEST RESULTS")
print(f"Coverage accuracy: {accuracy:.2f}%")
print(f"RSS MAE: {mae:.2f} dB")

# ==========================================
# 6. SAVE TRAINED MODEL
# ==========================================

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "features": features,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "rss_mean": rss_mean,
        "rss_std": rss_std,
        "test_accuracy": accuracy,
        "rss_mae": mae
    },
    output / "6g_ai_model.pth"
)

# ==========================================
# 7. SAVE TRAINING GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    train_losses,
    label="Training Loss"
)

plt.plot(
    val_losses,
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("6G AI Model Training")
plt.legend()

plt.savefig(
    output / "training_loss.png",
    dpi=200
)

print("AI model saved successfully!")

plt.show()
