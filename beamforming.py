
import sionna.rt as rt
import mitsuba as mi
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

output = (
    Path(__file__).parent
    / "beamforming_results"
)

output.mkdir(exist_ok=True)

frequency = 3.5e9

positions = [
    [8.5, 21, 50],
    [-65, -50, 50]
]

targets = [
    [100, 80, 1.5],
    [-100, -100, 1.5]
]

array_sizes = [1, 2, 4, 8]

results = []

# ==========================================
# 2. BEAMFORMING SIMULATION
# ==========================================

def simulate_beamforming(size):

    scene = rt.load_scene(
        rt.scene.munich
    )

    scene.frequency = frequency

    scene.bandwidth = 20e6
    scene.temperature = 290

    # Transmitter antenna array
    scene.tx_array = rt.PlanarArray(
        num_rows=size,
        num_cols=size,
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern="iso",
        polarization="V"
    )

    # Single-element receiver
    scene.rx_array = rt.PlanarArray(
        num_rows=1,
        num_cols=1,
        pattern="iso",
        polarization="V"
    )

    # Total network power: 40 dBm
    tower_power = (
        40 - 10 * np.log10(2)
    )

    # Add two network towers
    for i, position in enumerate(
        positions
    ):

        tower = rt.Transmitter(
            name=f"Tower_{i+1}",
            position=position,
            power_dbm=tower_power,
            display_radius=4
        )

        scene.add(tower)

        # Aim the array at selected target
        tower.look_at(targets[i])

    # ======================================
    # 3. NORMALIZED BEAMFORMING WEIGHTS
    # ======================================

    num_antennas = size * size

    weights = np.ones(
        num_antennas,
        dtype=np.complex64
    )

    weights /= np.sqrt(num_antennas)

    precoding = (
        mi.TensorXf(weights.real.copy()),
        mi.TensorXf(weights.imag.copy())
    )

    # ======================================
    # 4. RADIO PROPAGATION
    # ======================================

    solver = rt.RadioMapSolver()

    rm = solver(
        scene,
        max_depth=5,
        samples_per_tx=10**6,
        precoding_vec=precoding,
        cell_size=(5, 5),
        center=[0, 0, 1.5],
        size=[400, 400],
        orientation=[0, 0, 0]
    )

    # Extract RSS and SINR
    rss = np.asarray(rm.rss)

    sinr = np.asarray(rm.sinr)

    serving = np.argmax(
        rss,
        axis=0
    )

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

    joint = (
        np.isfinite(best_rss)
        & np.isfinite(best_sinr)
        & (best_rss >= 1e-11)
        & (best_sinr >= 1.0)
    )

    coverage = float(
        joint.mean() * 100
    )

    # Save RSS graph
    fig = rm.show(
        metric="rss",
        tx=None,
        vmin=-100,
        vmax=-20
    )

    fig.savefig(
        output / f"rss_{size}x{size}.png",
        dpi=200
    )

    plt.close(fig)

    # Save SINR graph
    fig = rm.show(
        metric="sinr",
        tx=None,
        vmin=-20,
        vmax=30
    )

    fig.savefig(
        output / f"sinr_{size}x{size}.png",
        dpi=200
    )

    plt.close(fig)

    return coverage


# ==========================================
# 5. COMPARE ANTENNA ARRAYS
# ==========================================

for size in array_sizes:

    print(
        f"Simulating {size}x{size} array..."
    )

    coverage = simulate_beamforming(
        size
    )

    results.append({
        "Array": f"{size}x{size}",
        "Antennas_Per_Tower": size * size,
        "Joint_Coverage": coverage
    })

    print(
        f"Joint coverage: {coverage:.2f}%"
    )

# ==========================================
# 6. SAVE RESULTS
# ==========================================

results = pd.DataFrame(results)

results.to_csv(
    output / "beamforming_results.csv",
    index=False
)

print("\nBEAMFORMING RESULTS")

print(results)

best = results.loc[
    results["Joint_Coverage"].idxmax()
]

print("\nBEST ANTENNA CONFIGURATION")

print(best)

# ==========================================
# 7. COMPARISON CHART
# ==========================================

plt.figure(figsize=(9, 5))

bars = plt.bar(
    results["Array"],
    results["Joint_Coverage"],
    color=[
        "orange",
        "royalblue",
        "green",
        "purple"
    ]
)

plt.bar_label(
    bars,
    fmt="%.2f%%"
)

plt.xlabel("Antenna Array")

plt.ylabel("Joint Coverage (%)")

plt.title(
    "Antenna Array and Beamforming Comparison"
)

plt.ylim(0, 110)

plt.savefig(
    output / "beamforming_comparison.png",
    dpi=200
)

print("Beamforming experiment completed!")

plt.show()
