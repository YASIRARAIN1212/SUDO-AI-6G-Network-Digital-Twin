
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
    / "adaptive_beam_results"
)

output.mkdir(exist_ok=True)

positions = [
    [8.5, 21, 50],
    [-65, -50, 50]
]

angles = list(range(0, 360, 45))

frequency = 3.5e9

array_size = 4

best_sinr_grid = np.zeros(
    (80, 80)
)

best_beam = np.full(
    (80, 80),
    -1
)

results = []

# ==========================================
# 2. BEAM SIMULATION FUNCTION
# ==========================================

def simulate(angle, size):

    scene = rt.load_scene(
        rt.scene.munich
    )

    scene.frequency = frequency
    scene.bandwidth = 20e6
    scene.temperature = 290

    scene.tx_array = rt.PlanarArray(
        num_rows=size,
        num_cols=size,
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern="iso",
        polarization="V"
    )

    scene.rx_array = rt.PlanarArray(
        num_rows=1,
        num_cols=1,
        pattern="iso",
        polarization="V"
    )

    power = 40 - 10*np.log10(2)

    radians = np.deg2rad(angle)

    # Create towers and steer the beams
    for i, pos in enumerate(positions):

        tower = rt.Transmitter(
            name=f"Tower_{i+1}",
            position=pos,
            power_dbm=power
        )

        scene.add(tower)

        target = [
    float(pos[0] + 100 * np.cos(radians)),
    float(pos[1] + 100 * np.sin(radians)),
    1.5
]

    tower.look_at(target)

    # Normalized precoding weights
    weights = np.ones(
        size*size,
        dtype=np.complex64
    )

    weights /= np.sqrt(size*size)

    precoding = (
        mi.TensorXf(weights.real.copy()),
        mi.TensorXf(weights.imag.copy())
    )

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

    rss = np.asarray(rm.rss)

    sinr = np.asarray(rm.sinr)

    # Strongest serving tower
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

    valid = (
        np.isfinite(best_rss)
        & np.isfinite(best_sinr)
        & (best_rss >= 1e-11)
        & (best_sinr >= 1.0)
    )

    coverage = float(
        valid.mean()*100
    )

    return (
        coverage,
        best_sinr,
        valid
    )


# ==========================================
# 3. SIMULATE OMNIDIRECTIONAL BASELINE
# ==========================================

print("Simulating 1x1 baseline...")

baseline, _, baseline_map = simulate(
    0, 1
)

print(
    f"Baseline coverage: {baseline:.2f}%"
)

# ==========================================
# 4. TEST ALL EIGHT BEAM DIRECTIONS
# ==========================================

for angle in angles:

    print(
        f"Testing beam direction {angle} degrees"
    )

    coverage, sinr, valid = simulate(
        angle,
        array_size
    )

    # Select the best valid beam state
    improved = (
        valid
        & (sinr > best_sinr_grid)
    )

    best_sinr_grid[improved] = (
        sinr[improved]
    )

    best_beam[improved] = angle

    results.append({
        "Beam_Direction": angle,
        "Joint_Coverage": coverage
    })

    print(
        f"Coverage: {coverage:.2f}%"
    )


# ==========================================
# 5. ADAPTIVE COVERAGE
# ==========================================

adaptive_map = best_beam >= 0

adaptive_coverage = float(
    adaptive_map.mean()*100
)

ranking = pd.DataFrame(results)

ranking.to_csv(
    output / "beam_direction_ranking.csv",
    index=False
)

print("\nFINAL ADAPTIVE BEAM RESULTS")

print(
    f"Baseline: {baseline:.2f}%"
)

print(
    f"Best fixed beam: "
    f"{ranking.Joint_Coverage.max():.2f}%"
)

print(
    f"Adaptive beam coverage: "
    f"{adaptive_coverage:.2f}%"
)

print(
    f"Difference from baseline: "
    f"{adaptive_coverage-baseline:.2f} pp"
)

# ==========================================
# 6. BEAM DIRECTION VISUALIZATION
# ==========================================

plt.figure(figsize=(8, 6))

plt.imshow(
    np.ma.masked_where(
        best_beam < 0,
        best_beam
    ),
    origin="lower",
    cmap="hsv",
    vmin=0,
    vmax=360
)

plt.colorbar(
    ticks=angles,
    label="Selected Beam Direction"
)

plt.title(
    "Adaptive Beam Selection Map"
)

plt.savefig(
    output / "selected_beam_map.png",
    dpi=200
)

# ==========================================
# 7. COVERAGE COMPARISON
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
    adaptive_map,
    origin="lower",
    cmap="RdYlGn",
    vmin=0,
    vmax=1
)

axes[1].set_title(
    f"Adaptive Coverage: "
    f"{adaptive_coverage:.2f}%"
)

plt.tight_layout()

plt.savefig(
    output / "adaptive_comparison.png",
    dpi=200
)

plt.show()
