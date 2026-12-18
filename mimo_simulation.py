
import sionna.rt as rt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

output = (
    Path(__file__).parent
    / "mimo_results"
)

output.mkdir(exist_ok=True)

frequency = 3.5e9

bandwidth = 20e6

num_subcarriers = 128

spacing = bandwidth / num_subcarriers

frequencies = rt.subcarrier_frequencies(
    num_subcarriers,
    spacing
)

antenna_counts = [1, 2, 4]

results = []
channels = {}

# ==========================================
# 2. MIMO CHANNEL SIMULATION
# ==========================================

def simulate_mimo(num_antennas):

    scene = rt.load_scene(
        rt.scene.munich
    )

    scene.frequency = frequency

    scene.bandwidth = bandwidth

    # Transmitter antennas
    scene.tx_array = rt.PlanarArray(
        num_rows=1,
        num_cols=num_antennas,
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern="iso",
        polarization="V"
    )

    # Receiver antennas
    scene.rx_array = rt.PlanarArray(
        num_rows=1,
        num_cols=num_antennas,
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern="iso",
        polarization="V"
    )

    # Create transmitter
    tx = rt.Transmitter(
        name="Base_Station",
        position=[8.5, 21, 50],
        power_dbm=40
    )

    # Create receiver
    rx = rt.Receiver(
        name="Mobile_User",
        position=[45, 90, 1.5]
    )

    scene.add(tx)
    scene.add(rx)

    # ======================================
    # 3. CALCULATE PROPAGATION PATHS
    # ======================================

    solver = rt.PathSolver(
        deterministic=True
    )

    paths = solver(
        scene=scene,
        max_depth=5,
        samples_per_src=500000,
        synthetic_array=True,
        los=True,
        specular_reflection=True,
        seed=42
    )

    # ======================================
    # 4. CHANNEL FREQUENCY RESPONSE
    # ======================================

    h_freq = paths.cfr(
        frequencies=frequencies,
        normalize=False,
        normalize_delays=True,
        out_type="numpy"
    )

    print(
        "Original channel tensor:",
        h_freq.shape
    )

    # Extract channel matrix
    # [RX antennas, TX antennas, subcarriers]
    H = h_freq[
        0, :, 0, :, 0, :
    ]

    # [subcarriers, RX antennas, TX antennas]
    H = H.transpose(2, 0, 1)

    print(
        "MIMO channel matrix:",
        H.shape
    )

    # ======================================
    # 5. SINGULAR VALUE DECOMPOSITION
    # ======================================

    singular_values = np.linalg.svd(
        H,
        compute_uv=False
    )

    strongest = singular_values[:, :1]

    # Effective spatial modes:
    # Within 20 dB of strongest mode
    effective_rank = np.sum(
        (
            singular_values
            >= strongest * 0.1
        )
        & (strongest > 0),
        axis=1
    )

    average_rank = float(
        effective_rank.mean()
    )

    print(
        f"Average effective rank: "
        f"{average_rank:.2f}"
    )

    # ======================================
    # 6. CHANNEL STRENGTH VISUALIZATION
    # ======================================

    plt.figure(figsize=(8, 5))

    for i in range(num_antennas):

        plt.plot(
            20*np.log10(
                np.maximum(
                    singular_values[:, i],
                    1e-30
                )
            ),
            label=f"Spatial mode {i+1}"
        )

    plt.xlabel("Subcarrier Index")

    plt.ylabel("Singular Value (dB)")

    plt.title(
        f"{num_antennas}x{num_antennas} "
        "MIMO Channel"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        output /
        f"mimo_{num_antennas}x{num_antennas}.png",
        dpi=200
    )

    plt.close()

    return H, average_rank


# ==========================================
# 7. COMPARE SISO AND MIMO
# ==========================================

for count in antenna_counts:

    print(
        f"\nSimulating {count}x{count}..."
    )

    H, rank = simulate_mimo(count)

    channels[f"H_{count}x{count}"] = H

    results.append({
        "Configuration": f"{count}x{count}",
        "TX_Antennas": count,
        "RX_Antennas": count,
        "Average_Effective_Rank": rank
    })

# ==========================================
# 8. SAVE CHANNEL MATRICES
# ==========================================

np.savez_compressed(
    output / "mimo_channels.npz",
    **channels,
    bandwidth_hz=bandwidth,
    carrier_frequency_hz=frequency
)

results = pd.DataFrame(results)

results.to_csv(
    output / "mimo_results.csv",
    index=False
)

print("\nFINAL MIMO RESULTS")

print(results)

# ==========================================
# 9. COMPARISON GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

bars = plt.bar(
    results["Configuration"],
    results["Average_Effective_Rank"],
    color=[
        "orange",
        "royalblue",
        "green"
    ]
)

plt.bar_label(
    bars,
    fmt="%.2f"
)

plt.xlabel("MIMO Configuration")

plt.ylabel("Average Effective Rank")

plt.title("MIMO Spatial Mode Comparison")

plt.ylim(0, 4.5)

plt.savefig(
    output / "mimo_comparison.png",
    dpi=200
)

print("\nMIMO simulation completed!")

plt.show()
