from pathlib import Path
from itertools import product
from copy import deepcopy
import csv
import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import folium

from streamlit_folium import st_folium
from PIL import Image


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE = Path(__file__).resolve().parent

RESULTS = BASE / "results"
LIVE = RESULTS / "dashboard"
DATA = BASE / "dataset" / "training_data.csv"
MODEL = BASE / "models" / "6g_ai_model.pth"
OPT = BASE / "optimization"

for folder in [
    RESULTS,
    LIVE,
    DATA.parent,
    MODEL.parent,
    OPT
]:
    folder.mkdir(parents=True, exist_ok=True)

POSITIONS = [
    (8.5, 21.0),
    (-65.0, -50.0),
    (60.0, 0.0)
]

FEATURES = [
    "user_x",
    "user_y",
    "user_z",
    "tower_x",
    "tower_y",
    "tower_z",
    "frequency_ghz",
    "power_dbm"
]

COLUMNS = [
    "scenario_id",
    *FEATURES,
    "rss_dbm",
    "has_signal",
    "covered"
]

THRESHOLD_DBM = -80.0

THRESHOLD_W = 10 ** (
    (THRESHOLD_DBM - 30) / 10
)


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def array(value):

    return np.asarray(
        value.numpy()
        if hasattr(value, "numpy")
        else value
    )


def dump_json(path, payload):

    path.write_text(
        json.dumps(
            payload,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def read_json(path):

    if path.exists():

        try:

            return json.loads(
                path.read_text(encoding="utf-8")
            )

        except (OSError, ValueError):

            return None

    return None


# ==========================================
# 3. SIONNA SIMULATION ENGINE
# ==========================================

def simulation(
    positions,
    frequency,
    power,
    samples,
    environment="Munich city"
):

    import sionna.rt as rt

    if environment == "Munich city":

        scene = rt.load_scene(
            rt.scene.munich
        )

    else:

        scene = rt.load_scene()

    scene.frequency = float(frequency) * 1e9

    # Antenna configuration

    scene.tx_array = rt.PlanarArray(
        num_rows=1,
        num_cols=1,
        pattern="iso",
        polarization="V"
    )

    scene.rx_array = scene.tx_array

    # Equal total network transmit power

    individual_power = (
        float(power)
        - 10 * np.log10(len(positions))
    )

    # Add network towers

    for index, pos in enumerate(positions):

        tower = rt.Transmitter(
            name=f"Tower_{index+1}",
            position=list(pos),
            power_dbm=float(individual_power),
            display_radius=4
        )

        scene.add(tower)

    # Radio map solver

    solver = rt.RadioMapSolver()

    rm = solver(
        scene,
        max_depth=(
            5 if environment == "Munich city"
            else 3
        ),
        samples_per_tx=int(samples),
        cell_size=(5, 5),
        center=[0, 0, 1.5],
        size=[400, 400],
        orientation=[0, 0, 0]
    )

    rss = array(rm.rss)

    best = np.max(rss, axis=0)

    valid = (
        np.isfinite(best)
        & (best > 0)
    )

    covered = (
        np.isfinite(best)
        & (best >= THRESHOLD_W)
    )

    metrics = {
        "frequency": float(frequency),
        "power": float(power),
        "towers": len(positions),
        "height": float(positions[0][2]),
        "environment": environment,
        "samples": int(samples),
        "coverage": float(
            covered.mean() * 100
        ),
        "sampled": float(
            valid.mean() * 100
        ),
        "grid_cells": int(best.size)
    }

    return scene, rm, metrics


# ==========================================
# 4. SAVE COVERAGE AND SINR GRAPH
# ==========================================

def save_radio_plot(
    rm,
    path,
    metric="rss"
):

    limits = (
        (-100, -30)
        if metric == "rss"
        else (-20, 30)
    )

    fig = rm.show(
        metric=metric,
        tx=None,
        vmin=limits[0],
        vmax=limits[1]
    )

    fig.savefig(
        path,
        dpi=170,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 5. INTERACTIVE 3D DIGITAL TWIN
# ==========================================

def interactive_figure(
    scene,
    rm,
    positions
):

    import mitsuba as mi
    import plotly.graph_objects as go

    vertices = []
    faces = []

    offset = 0
    skipped = 0

    # Extract city building geometry

    for obj in scene.objects.values():

        try:

            params = mi.traverse(
                obj.mi_mesh
            )

            v = array(
                params["vertex_positions"]
            ).reshape(-1, 3)

            f = array(
                params["faces"]
            ).astype(np.int64).reshape(-1, 3)

            if not len(v) or not len(f):

                continue

            vertices.append(v)
            faces.append(f + offset)

            offset += len(v)

        except (
            KeyError,
            AttributeError,
            RuntimeError,
            ValueError,
            TypeError
        ):

            skipped += 1

    fig = go.Figure()

    # Building mesh

    if vertices:

        v = np.concatenate(vertices)

        f = np.concatenate(faces)

        fig.add_trace(
            go.Mesh3d(
                x=v[:, 0],
                y=v[:, 1],
                z=v[:, 2],
                i=f[:, 0],
                j=f[:, 1],
                k=f[:, 2],
                name="Sionna City Geometry",
                color="#8d99ae",
                opacity=0.72,
                flatshading=True,
                hoverinfo="skip"
            )
        )

    # Wireless coverage points

    centers = array(
        rm.cell_centers
    ).reshape(-1, 3)

    best = np.max(
        array(rm.rss),
        axis=0
    ).reshape(-1)

    valid = (
        np.isfinite(best)
        & (best > 0)
    )

    p = centers[valid]

    dbm = (
        10 * np.log10(best[valid]) + 30
    )

    fig.add_trace(
        go.Scatter3d(
            x=p[:, 0],
            y=p[:, 1],
            z=p[:, 2],
            mode="markers",
            name="Received Signal Strength",
            marker=dict(
                size=3,
                color=dbm,
                colorscale="Viridis",
                cmin=-100,
                cmax=-30,
                colorbar=dict(
                    title="RSS (dBm)"
                )
            ),
            customdata=dbm,
            hovertemplate=(
                "RSS: %{customdata:.1f} dBm"
                "<extra></extra>"
            )
        )
    )

    # Tower markers

    for i, pos in enumerate(positions):

        fig.add_trace(
            go.Scatter3d(
                x=[pos[0]],
                y=[pos[1]],
                z=[pos[2]],
                mode="markers+text",
                marker=dict(
                    size=7,
                    color="#76b900"
                ),
                text=[f"Tower {i+1}"],
                textposition="top center",
                name=f"Tower {i+1}"
            )
        )

    fig.update_layout(
        template="plotly_dark",
        height=650,
        scene=dict(
            xaxis_title="X (m)",
            yaxis_title="Y (m)",
            zaxis_title="Height (m)",
            aspectmode="data",
            dragmode="orbit"
        ),
        margin=dict(
            l=0,
            r=0,
            b=0,
            t=20
        )
    )

    return fig, skipped


# ==========================================
# 6. CITY RENDERING ENGINE
# ==========================================

def render_live(
    scene,
    rm,
    positions
):

    import sionna.rt as rt

    # Scientific RSS graph

    save_radio_plot(
        rm,
        LIVE / "city_coverage.png"
    )

    # SINR interference graph

    save_radio_plot(
        rm,
        LIVE / "city_sinr.png",
        "sinr"
    )

    # Camera configurations

    views = [
        (
            "smart_city_map.png",
            [0, -1, 550],
            (1000, 1000)
        ),
        (
            "city_3d.png",
            [250, -250, 220],
            (1200, 900)
        )
    ]

    for name, position, resolution in views:

        camera = rt.Camera(
            position=position,
            look_at=[0, 0, 0]
        )

        scene.render_to_file(
            camera=camera,
            filename=str(LIVE / name),
            radio_map=rm,
            rm_metric="rss",
            rm_tx=None,
            rm_vmin=-100,
            rm_vmax=-30,
            resolution=resolution,
            num_samples=32,
            show_devices=True
        )

    # Interactive 3D output

    path = LIVE / "interactive_city.json"

    path.unlink(missing_ok=True)

    try:

        fig, skipped = interactive_figure(
            scene,
            rm,
            positions
        )

        fig.write_json(str(path))

        if skipped:

            return (
                f"{skipped} unsupported meshes skipped."
            )

        return None

    except Exception as exc:

        return (
            "Interactive 3D could not be built. "
            "Rendered views remain available: "
            f"{exc}"
        )


# ==========================================
# 7. MULTIPLE TOWER COMPARISON
# ==========================================

def compare_towers(
    frequency,
    power,
    height,
    samples,
    progress
):

    rows = []

    for count in [1, 2, 3]:

        progress(
            (count - 1) / 3,
            f"Simulating {count} tower(s)"
        )

        positions = [
            (x, y, height)
            for x, y in POSITIONS[:count]
        ]

        scene, rm, metrics = simulation(
            positions,
            frequency,
            power,
            samples
        )

        save_radio_plot(
            rm,
            RESULTS / f"{count}_tower_coverage.png"
        )

        rows.append({
            "Number_of_Towers": count,
            "Coverage_Percentage": metrics["coverage"],
            "frequency_ghz": frequency,
            "total_power_dbm": power,
            "tower_height": height,
            "samples_per_tx": samples
        })

    frame = pd.DataFrame(rows)

    frame.to_csv(
        RESULTS / "network_results.csv",
        index=False
    )

    fig, ax = plt.subplots(
        figsize=(7, 4)
    )

    bars = ax.bar(
        frame.Number_of_Towers.astype(str),
        frame.Coverage_Percentage,
        color=[
            "#dd9638",
            "#4d88c8",
            "#76b900"
        ]
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%"
    )

    ax.set(
        xlabel="Number of Towers",
        ylabel="Grid Coverage (%)",
        ylim=(0, 110)
    )

    fig.tight_layout()

    fig.savefig(
        RESULTS / "network_comparison.png",
        dpi=160
    )

    plt.close(fig)

    progress(
        1.0,
        "Tower comparison completed"
    )


# ==========================================
# 8. AI DATASET GENERATION
# ==========================================

def generate_dataset(
    samples,
    progress
):

    cases = list(
        product(
            POSITIONS,
            [3.5, 28.0],
            [40.0, 50.0]
        )
    )

    temp = DATA.with_suffix(".csv.tmp")

    total = 0

    try:

        with temp.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow(COLUMNS)

            for index, (
                position,
                frequency,
                height
            ) in enumerate(cases, 1):

                progress(
                    (index - 1) / len(cases),
                    f"Scenario {index}/{len(cases)}"
                )

                _, rm, _ = simulation(
                    [
                        (
                            position[0],
                            position[1],
                            height
                        )
                    ],
                    frequency,
                    40,
                    samples
                )

                centers = array(
                    rm.cell_centers
                ).reshape(-1, 3)

                rss = array(
                    rm.rss
                )[0].reshape(-1)

                for point, signal in zip(
                    centers,
                    rss
                ):

                    valid = bool(
                        np.isfinite(signal)
                        and signal > 0
                    )

                    dbm = (
                        float(
                            10 * np.log10(signal) + 30
                        )
                        if valid
                        else ""
                    )

                    writer.writerow([
                        index,
                        *point,
                        *position,
                        height,
                        frequency,
                        40,
                        dbm,
                        int(valid),
                        int(
                            valid
                            and signal >= THRESHOLD_W
                        )
                    ])

                    total += 1

        temp.replace(DATA)

    finally:

        temp.unlink(missing_ok=True)

    dump_json(
        DATA.parent / "dataset_metadata.json",
        {
            "records": total,
            "scenarios": len(cases),
            "samples_per_tx": int(samples),
            "coverage_threshold_dbm": THRESHOLD_DBM
        }
    )

    progress(
        1.0,
        "Dataset completed"
    )

    return total


# ==========================================
# 9. PYTORCH NEURAL NETWORK
# ==========================================

def make_model():

    import torch.nn as nn

    return nn.Sequential(

        nn.Linear(8, 64),

        nn.ReLU(),

        nn.Linear(64, 64),

        nn.ReLU(),

        nn.Linear(64, 32),

        nn.ReLU(),

        nn.Linear(32, 2)

    )


def load_training_data():

    if not DATA.exists():

        raise FileNotFoundError(
            "Generate the training dataset first."
        )

    data = pd.read_csv(DATA)

    missing = sorted(
        set(COLUMNS) - set(data.columns)
    )

    if missing:

        raise ValueError(
            "Missing dataset columns: "
            + ", ".join(missing)
        )

    if (
        not len(data)
        or data[FEATURES].isna().any().any()
    ):

        raise ValueError(
            "Dataset empty or missing input values."
        )

    return data


# ==========================================
# 10. AI MODEL TRAINING
# ==========================================

def train_model(
    epochs,
    progress
):

    import torch
    import torch.nn.functional as F

    from torch.utils.data import (
        DataLoader,
        TensorDataset
    )

    data = load_training_data()

    # Split independent scenarios

    groups = data.scenario_id.unique().copy()

    if len(groups) < 5:

        raise ValueError(
            "At least five independent scenarios "
            "are required."
        )

    rng = np.random.default_rng(42)

    rng.shuffle(groups)

    ntrain = min(
        len(groups) - 2,
        max(
            1,
            int(len(groups) * 0.67)
        )
    )

    nval = max(
        1,
        int(len(groups) * 0.17)
    )

    nval = min(
        nval,
        len(groups) - ntrain - 1
    )

    train_groups = groups[:ntrain]

    val_groups = groups[
        ntrain:ntrain+nval
    ]

    test_groups = groups[
        ntrain+nval:
    ]

    train = data[
        data.scenario_id.isin(train_groups)
    ]

    val = data[
        data.scenario_id.isin(val_groups)
    ]

    test = data[
        data.scenario_id.isin(test_groups)
    ]

    # Normalize using training data only

    mean = train[FEATURES].mean().to_numpy()

    std = train[FEATURES].std().to_numpy()

    std = np.where(
        np.isfinite(std) & (std > 1e-6),
        std,
        1.0
    )

    valid_train = train.loc[
        np.isfinite(train.rss_dbm),
        "rss_dbm"
    ]

    if len(valid_train) < 2:

        raise ValueError(
            "Not enough measurable RSS values."
        )

    rss_mean = float(valid_train.mean())

    rss_std = max(
        float(valid_train.std()),
        1e-6
    )

    def prepare(frame):

        valid = np.isfinite(
            frame.rss_dbm.to_numpy()
        )

        rss = np.where(
            valid,
            frame.rss_dbm.to_numpy(),
            rss_mean
        )

        return TensorDataset(

            torch.tensor(
                (
                    frame[FEATURES].to_numpy()
                    - mean
                ) / std,
                dtype=torch.float32
            ),

            torch.tensor(
                frame.covered.to_numpy(),
                dtype=torch.float32
            ),

            torch.tensor(
                (rss - rss_mean) / rss_std,
                dtype=torch.float32
            ),

            torch.tensor(
                valid,
                dtype=torch.bool
            )

        )

    loaders = [

        DataLoader(
            prepare(frame),
            batch_size=512,
            shuffle=index == 0
        )

        for index, frame in enumerate(
            [train, val, test]
        )

    ]

    torch.manual_seed(42)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = make_model().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    def epoch(loader, training):

        model.train(training)

        accumulated = 0.0
        count = 0

        for x, c, r, v in loader:

            x, c, r, v = (
                a.to(device)
                for a in (x, c, r, v)
            )

            if training:

                optimizer.zero_grad()

            with torch.set_grad_enabled(training):

                pred = model(x)

                if v.any():

                    signal_loss = F.mse_loss(
                        pred[v, 1],
                        r[v]
                    )

                else:

                    signal_loss = (
                        pred[:, 1].sum() * 0
                    )

                loss = (

                    F.binary_cross_entropy_with_logits(
                        pred[:, 0],
                        c
                    )

                    + signal_loss

                )

                if training:

                    loss.backward()

                    optimizer.step()

            accumulated += loss.item() * len(x)

            count += len(x)

        return accumulated / count

    best_loss = float("inf")

    weights = None

    train_losses = []
    val_losses = []

    for i in range(epochs):

        training_loss = epoch(
            loaders[0],
            True
        )

        validation_loss = epoch(
            loaders[1],
            False
        )

        train_losses.append(
            training_loss
        )

        val_losses.append(
            validation_loss
        )

        if validation_loss < best_loss:

            best_loss = validation_loss

            weights = deepcopy(
                model.state_dict()
            )

        progress(

            (i + 1) / epochs,

            f"Epoch {i+1}/{epochs} | "

            f"Train {training_loss:.4f} | "

            f"Validation {validation_loss:.4f}"

        )

    if weights is None:

        raise RuntimeError(
            "Training did not produce finite loss."
        )

    model.load_state_dict(weights)

    model.eval()

    # Test model

    correct = 0
    total = 0
    tp = 0
    tn = 0
    fp = 0
    fn = 0
    valid_count = 0

    absolute_error = 0.0

    with torch.no_grad():

        for x, c, r, v in loaders[2]:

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

            total += len(x)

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

            absolute_error += (

                pred[v, 1] - r[v]

            ).abs().sum().item() * rss_std

            valid_count += v.sum().item()

    accuracy = 100 * correct / total

    mae = (

        absolute_error / valid_count

        if valid_count

        else None

    )

    balanced = (

        50 * (
            tp / (tp + fn)
            + tn / (tn + fp)
        )

        if (tp + fn and tn + fp)

        else None

    )

    model.cpu()

    # Save trained model

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "features": FEATURES,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "rss_mean": rss_mean,
        "rss_std": rss_std,
        "test_accuracy": accuracy,
        "rss_mae": mae
    }

    temp = MODEL.with_suffix(".pth.tmp")

    torch.save(
        checkpoint,
        temp
    )

    temp.replace(MODEL)

    # Model evaluation metrics

    metrics = {

        "coverage_accuracy": accuracy,

        "rss_mae": mae,

        "balanced_accuracy": balanced,

        "device": str(device),

        "train_scenarios": [
            int(v) for v in train_groups
        ],

        "validation_scenarios": [
            int(v) for v in val_groups
        ],

        "test_scenarios": [
            int(v) for v in test_groups
        ],

        "test_records": total,

        "valid_rss_records": valid_count

    }

    dump_json(
        MODEL.parent / "training_metrics.json",
        metrics
    )

    # Training graph

    fig, ax = plt.subplots(
        figsize=(7, 4)
    )

    ax.plot(
        range(1, epochs + 1),
        train_losses,
        label="Training"
    )

    ax.plot(
        range(1, epochs + 1),
        val_losses,
        label="Validation"
    )

    ax.set(
        xlabel="Epoch",
        ylabel="Loss"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        MODEL.parent / "training_loss.png",
        dpi=160
    )

    plt.close(fig)

    return metrics


# ==========================================
# 11. AI TOWER LOCATION OPTIMIZATION
# ==========================================

def optimize(
    frequency,
    samples,
    progress
):

    import torch

    if not MODEL.exists():

        raise FileNotFoundError(
            "Train the AI model first."
        )

    data = load_training_data()

    checkpoint = torch.load(
        MODEL,
        map_location="cpu",
        weights_only=True
    )

    if list(checkpoint["features"]) != FEATURES:

        raise ValueError(
            "Model features do not match. "
            "Retrain the model."
        )

    model = make_model()

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    users = data[

        data.scenario_id
        == data.scenario_id.iloc[0]

    ][
        [
            "user_x",
            "user_y",
            "user_z"
        ]
    ].to_numpy()

    mean = np.array(
        checkpoint["mean"]
    )

    std = np.array(
        checkpoint["std"]
    )

    rows = []

    # Evaluate candidate locations

    for position, height in product(
        POSITIONS,
        [40.0, 50.0]
    ):

        features = np.column_stack([

            users,

            np.tile(
                [
                    *position,
                    height,
                    frequency,
                    40.0
                ],
                (len(users), 1)
            )

        ])

        with torch.no_grad():

            inputs = torch.tensor(
                (features - mean) / std,
                dtype=torch.float32
            )

            prob = torch.sigmoid(
                model(inputs)[:, 0]
            )

        rows.append({

            "tower_x": position[0],

            "tower_y": position[1],

            "tower_height": height,

            "predicted_coverage": float(
                (prob >= 0.5)
                .float()
                .mean()
                .item() * 100
            ),

            "mean_coverage_probability": float(
                prob.mean().item()
            )

        })

    ranking = pd.DataFrame(rows).sort_values(

        [
            "predicted_coverage",
            "mean_coverage_probability"
        ],

        ascending=False

    )

    ranking.to_csv(

        OPT / "candidate_ranking.csv",

        index=False

    )

    best = ranking.iloc[0]

    recommendation = [

        float(best.tower_x),

        float(best.tower_y),

        float(best.tower_height)

    ]

    baseline = [8.5, 21.0, 40.0]

    # Validate baseline configuration

    progress(
        0.3,
        "Verifying baseline using Sionna"
    )

    _, rm, metrics = simulation(

        [baseline],

        frequency,

        40,

        samples

    )

    before = metrics["coverage"]

    save_radio_plot(

        rm,

        OPT / "baseline_coverage.png"

    )

    # Validate AI recommendation

    progress(
        0.65,
        "Verifying AI-recommended tower"
    )

    _, rm, metrics = simulation(

        [recommendation],

        frequency,

        40,

        samples

    )

    after = metrics["coverage"]

    save_radio_plot(

        rm,

        OPT / "optimized_coverage.png"

    )

    summary = {

        "baseline_position": baseline,

        "recommended_position": recommendation,

        "baseline_coverage": before,

        "optimized_coverage": after,

        "improvement": after - before,

        "frequency_ghz": float(frequency),

        "power_dbm": 40,

        "predicted_coverage": float(
            best.predicted_coverage
        ),

        "samples_per_tx": int(samples)

    }

    dump_json(

        OPT / "optimization_summary.json",

        summary

    )

    # Optimization comparison graph

    fig, ax = plt.subplots(
        figsize=(7, 4)
    )

    bars = ax.bar(

        [
            "Original",
            "AI Recommended"
        ],

        [before, after],

        color=[
            "#d49a3b",
            "#76b900"
        ]

    )

    ax.bar_label(
        bars,
        fmt="%.2f%%"
    )

    ax.set(
        ylabel="Verified Grid Coverage (%)",
        ylim=(0, 110)
    )

    fig.tight_layout()

    fig.savefig(

        OPT / "optimization_comparison.png",

        dpi=160

    )

    plt.close(fig)

    progress(
        1.0,
        "Optimization completed"
    )

    return summary


# ==========================================
# 12. STREAMLIT DASHBOARD CONFIGURATION
# ==========================================

st.set_page_config(

    page_title="6G Network Digital Twin",

    page_icon="📡",

    layout="wide"

)

st.title(
    "📡 6G Network Digital Twin"
)

st.caption(
    "NVIDIA Sionna RT · PyTorch · Wireless Coverage Research"
)


def progress_bar():

    bar = st.progress(
        0,
        text="Preparing..."
    )

    return lambda value, message: bar.progress(

        min(
            1.0,
            max(0.0, float(value))
        ),

        text=message

    )


def existing_image(name):

    paths = [

        LIVE / name,

        RESULTS / name,

        BASE / name,

        BASE.parent / name

    ]

    for path in paths:

        if path.exists():

            return path

    return None


def show_image(path, caption=None):

    if path and path.exists():

        st.image(
            str(path),
            caption=caption
        )

    else:

        st.caption(
            "No output yet. Run the relevant simulation."
        )


def download(path, label):

    if path.exists():

        st.download_button(

            label,

            data=path.read_bytes(),

            file_name=path.name,

            key=f"download_{path.name}"

        )


# ==========================================
# 13. SIDEBAR NETWORK SETTINGS
# ==========================================

with st.sidebar:

    st.header(
        "Network Configuration"
    )

    with st.form("simulation_settings"):

        environment = st.selectbox(

            "Scene",

            [
                "Munich city",
                "Empty environment"
            ]

        )

        frequency = st.selectbox(

            "Carrier Frequency (GHz)",

            [
                3.5,
                28.0,
                60.0
            ]

        )

        power = st.slider(

            "Total Transmit Power (dBm)",

            20,

            46,

            40

        )

        tower_count = st.selectbox(

            "Number of Towers",

            [1, 2, 3]

        )

        height = st.slider(

            "Tower Height (m)",

            25,

            60,

            40

        )

        samples = st.selectbox(

            "Rays per Tower",

            [
                250000,
                1000000,
                5000000
            ],

            index=1

        )

        run = st.form_submit_button(

            "Run Network Simulation",

            type="primary"

        )

    st.caption(
        "3.5 GHz is a baseline frequency. "
        "Higher frequencies are research scenarios."
    )

    st.divider()

    st.caption(
        "Simulation: 400 × 400 metres"
    )

    st.caption(
        "Cell size: 5 × 5 metres"
    )

    st.caption(
        "Receiver height: 1.5 metres"
    )


# ==========================================
# 14. RUN NETWORK SIMULATION
# ==========================================

if run:

    try:

        with st.spinner(
            "Calculating coverage and rendering city..."
        ):

            positions = [

                (x, y, height)

                for x, y in POSITIONS[:tower_count]

            ]

            if (
                environment == "Empty environment"
                and tower_count == 1
            ):

                positions = [
                    (0.0, 0.0, height)
                ]

            scene, rm, metrics = simulation(

                positions,

                frequency,

                power,

                samples,

                environment

            )

            warning = render_live(

                scene,

                rm,

                positions

            )

            metrics["positions"] = [

                list(p)

                for p in positions

            ]

            dump_json(

                LIVE / "dashboard_metrics.json",

                metrics

            )

        st.success(
            "Network simulation completed."
        )

        if warning:

            st.warning(warning)

    except Exception as exc:

        st.error(
            "Simulation failed. See error below."
        )

        st.exception(exc)


# ==========================================
# 15. MAIN PERFORMANCE METRICS
# ==========================================

metrics = read_json(

    LIVE / "dashboard_metrics.json"

)

if metrics:

    a, b, c, d = st.columns(4)

    a.metric(

        "Frequency",

        f"{metrics['frequency']:g} GHz"

    )

    b.metric(

        "Network Towers",

        metrics["towers"]

    )

    c.metric(

        "Total Power",

        f"{metrics['power']:g} dBm"

    )

    d.metric(

        "Grid Coverage ≥ -80 dBm",

        f"{metrics['coverage']:.2f}%"

    )

    st.caption(

        f"Last completed simulation: "

        f"{metrics['environment']} | "

        f"{metrics['sampled']:.1f}% of cells "

        "had non-zero sampled RSS."

    )

else:

    st.info(

        "Choose a scenario in the sidebar "

        "and run the network simulation."

    )


# ==========================================
# 16. DASHBOARD TABS
# ==========================================

tabs = st.tabs([

    "🌍 Street Map",

    "📡 Coverage Map",

    "🏙️ 3D Digital Twin",

    "📊 Signal Analytics",

    "🗼 Tower Comparison",

    "📁 Dataset",

    "🧠 AI Training",

    "⚡ AI Optimization"

])


# ==========================================
# TAB 1: STREET MAP
# ==========================================

with tabs[0]:

    st.subheader(
        "Geographic Planning Reference"
    )

    st.caption(

        "Munich OpenStreetMap reference. "

        "Click any point to view its "

        "latitude and longitude."

    )

    street = folium.Map(

        location=[48.137, 11.575],

        zoom_start=13,

        tiles="OpenStreetMap"

    )

    folium.LatLngPopup().add_to(street)

    st_folium(

        street,

        height=560,

        returned_objects=[],

        key="street_map"

    )

    st.info(

        "This geographic street map is not yet "

        "aligned with the local Sionna simulation."

    )


# ==========================================
# TAB 2: INTERACTIVE COVERAGE MAP
# ==========================================

with tabs[1]:

    st.subheader(
        "Interactive Local Coverage Map"
    )

    path = existing_image(
        "smart_city_map.png"
    )

    if path:

        with Image.open(path) as img:

            image_width, image_height = img.size

        local = folium.Map(

            location=[
                image_height / 2,
                image_width / 2
            ],

            tiles=None,

            crs="Simple",

            zoom_start=0,

            min_zoom=-4

        )

        folium.raster_layers.ImageOverlay(

            name="Sionna Signal Coverage",

            image=str(path),

            bounds=[

                [0, 0],

                [image_height, image_width]

            ],

            opacity=1

        ).add_to(local)

        local.fit_bounds([

            [0, 0],

            [image_height, image_width]

        ])

        folium.LayerControl().add_to(local)

        st_folium(

            local,

            height=630,

            returned_objects=[],

            key="local_map"

        )

        download(
            path,
            "Download Coverage Map"
        )

    else:

        st.info(
            "Run the network simulation first."
        )

    st.caption(
        "Zoomable coverage in local image coordinates."
    )


# ==========================================
# TAB 3: INTERACTIVE 3D DIGITAL TWIN
# ==========================================

with tabs[2]:

    st.subheader(
        "Interactive 3D Digital Twin"
    )

    path = LIVE / "interactive_city.json"

    if path.exists():

        try:

            import plotly.io as pio

            figure = pio.read_json(
                str(path)
            )

            st.plotly_chart(

                figure,

                width="stretch",

                key="city_3d_plot"

            )

            st.caption(

                "Drag to rotate, scroll to zoom, "

                "and hover over signal points."

            )

        except Exception as exc:

            st.warning(
                f"Interactive 3D unavailable: {exc}"
            )

    else:

        st.info(

            "Run a new simulation to create "

            "the interactive 3D model."

        )

    show_image(

        existing_image("city_3d.png"),

        "Rendered 3D City"

    )


# ==========================================
# TAB 4: SIGNAL ANALYTICS
# ==========================================

with tabs[3]:

    st.subheader(
        "Signal Strength and Interference"
    )

    a, b = st.columns(2)

    with a:

        show_image(

            existing_image("city_coverage.png"),

            "Received Signal Strength (RSS)"

        )

    with b:

        show_image(

            LIVE / "city_sinr.png",

            "Best Signal-to-Interference-plus-Noise Ratio"

        )

    st.caption(

        "Strong RSS does not necessarily mean strong SINR. "

        "Missing cells can be caused by geometry, "

        "zero signal or insufficient ray sampling."

    )


# ==========================================
# TAB 5: MULTIPLE TOWER COMPARISON
# ==========================================

with tabs[4]:

    st.subheader(
        "Phase 3 — Tower Comparison"
    )

    st.caption(

        "Compare one, two and three towers "

        "using equal total transmit power."

    )

    if st.button(

        "Run Tower Comparison",

        key="compare"

    ):

        try:

            compare_towers(

                frequency,

                power,

                height,

                samples,

                progress_bar()

            )

            st.success(
                "Tower comparison completed."
            )

        except Exception as exc:

            st.exception(exc)

    path = RESULTS / "network_results.csv"

    if path.exists():

        st.dataframe(

            pd.read_csv(path),

            hide_index=True

        )

        show_image(

            RESULTS / "network_comparison.png"

        )

        download(

            path,

            "Download Comparison Data"

        )

        for col, i in zip(

            st.columns(3),

            range(1, 4)

        ):

            with col:

                show_image(

                    RESULTS / f"{i}_tower_coverage.png",

                    f"{i} Tower(s)"

                )


# ==========================================
# TAB 6: DATASET GENERATION
# ==========================================

with tabs[5]:

    st.subheader(
        "Phase 4 — AI Dataset Generation"
    )

    st.write(

        "12 scenario groups: three tower locations, "

        "two heights and two operating frequencies."

    )

    if DATA.exists():

        try:

            frame = load_training_data()

            a, b = st.columns(2)

            a.metric(

                "Training Records",

                f"{len(frame):,}"

            )

            b.metric(

                "Simulation Scenarios",

                frame.scenario_id.nunique()

            )

            st.dataframe(

                frame.head(30),

                hide_index=True

            )

            download(

                DATA,

                "Download Training Dataset"

            )

        except Exception as exc:

            st.warning(str(exc))

    ds_samples = st.selectbox(

        "Dataset Rays per Tower",

        [

            250000,

            1000000,

            5000000

        ],

        index=1

    )

    if st.button(

        "Generate / Replace Training Dataset"

    ):

        try:

            n = generate_dataset(

                ds_samples,

                progress_bar()

            )

            st.success(

                f"Dataset generated: {n:,} records. "

                "Refresh to view."

            )

        except Exception as exc:

            st.exception(exc)

    st.caption(

        "Regenerating replaces your existing CSV "

        "after successful completion. "

        "Retrain the AI model afterward."

    )


# ==========================================
# TAB 7: ARTIFICIAL INTELLIGENCE TRAINING
# ==========================================

with tabs[6]:

    st.subheader(

        "Phase 5 — PyTorch AI Training"

    )

    st.caption(

        "Train a neural network using separate "

        "training, validation and test scenarios."

    )

    epochs = st.slider(

        "Training Epochs",

        5,

        50,

        30

    )

    if st.button(

        "Train / Replace AI Model",

        type="primary"

    ):

        try:

            m = train_model(

                epochs,

                progress_bar()

            )

            st.success(

                f"Model trained on {m['device']}."

            )

        except Exception as exc:

            st.exception(exc)

    m = read_json(

        MODEL.parent / "training_metrics.json"

    )

    if m:

        a, b, c = st.columns(3)

        a.metric(

            "Test Coverage Accuracy",

            f"{m['coverage_accuracy']:.2f}%"

        )

        b.metric(

            "RSS Prediction MAE",

            f"{m['rss_mae']:.2f} dB"

            if m["rss_mae"] is not None

            else "N/A"

        )

        c.metric(

            "Balanced Accuracy",

            f"{m['balanced_accuracy']:.2f}%"

            if m["balanced_accuracy"] is not None

            else "N/A"

        )

        with st.expander(

            "View Dataset Split"

        ):

            st.json(m)

    elif MODEL.exists():

        st.info(

            "Existing trained model found. "

            "Retrain to generate dashboard metrics."

        )

    show_image(

        MODEL.parent / "training_loss.png"

    )

    download(

        MODEL,

        "Download Trained AI Model"

    )

    st.caption(

        "The initial model uses limited simulation "

        "scenarios and constant transmit power."

    )


# ==========================================
# TAB 8: AI NETWORK OPTIMIZATION
# ==========================================

with tabs[7]:

    st.subheader(

        "Phases 6–7 — AI Network Optimization"

    )

    st.caption(

        "The neural network ranks six candidate "

        "single-tower configurations. Sionna then "

        "validates the original and AI-selected tower."

    )

    opt_frequency = st.selectbox(

        "Optimization Frequency (GHz)",

        [3.5, 28.0],

        key="opt_frequency"

    )

    opt_samples = st.selectbox(

        "Validation Rays per Tower",

        [

            250000,

            1000000,

            5000000

        ],

        index=1,

        key="opt_samples"

    )

    if st.button(

        "Recommend Best Tower Location",

        type="primary"

    ):

        try:

            optimize(

                opt_frequency,

                opt_samples,

                progress_bar()

            )

            st.success(

                "AI recommendation verified using Sionna."

            )

        except Exception as exc:

            st.exception(exc)

    report = read_json(

        OPT / "optimization_summary.json"

    )

    if report:

        a, b, c = st.columns(3)

        a.metric(

            "Baseline Coverage",

            f"{report['baseline_coverage']:.2f}%"

        )

        b.metric(

            "AI Selected Coverage",

            f"{report['optimized_coverage']:.2f}%"

        )

        c.metric(

            "Coverage Difference",

            f"{report['improvement']:+.2f} pp"

        )

        if report["improvement"] <= 0:

            st.info(

                "The AI recommendation did not improve "

                "verified coverage. Keep the baseline "

                "or investigate other configurations."

            )

        st.write(

            "Recommended Tower Coordinates:",

            report["recommended_position"]

        )

        st.write(

            "Validated Frequency:",

            report["frequency_ghz"],

            "GHz"

        )

        if "predicted_coverage" in report:

            st.write(

                "AI Predicted Coverage:",

                f"{report['predicted_coverage']:.2f}%"

            )

        a, b = st.columns(2)

        with a:

            show_image(

                OPT / "baseline_coverage.png",

                "Original Tower Configuration"

            )

        with b:

            show_image(

                OPT / "optimized_coverage.png",

                "AI Recommended Configuration"

            )

        show_image(

            OPT / "optimization_comparison.png"

        )

        download(

            OPT / "optimization_summary.json",

            "Download Optimization Report"

        )

    ranking_path = (

        OPT / "candidate_ranking.csv"

    )

    if ranking_path.exists():

        st.subheader(
            "AI Candidate Ranking"
        )

        st.dataframe(

            pd.read_csv(ranking_path),

            hide_index=True

        )

        download(

            ranking_path,

            "Download Candidate Ranking"

        )

    st.caption(

        "Coverage represents simulation grid cells "

        "meeting the -80 dBm threshold. "

        "It is not field-measured coverage."

    )