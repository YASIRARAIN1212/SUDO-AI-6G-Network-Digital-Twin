
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

base = Path(__file__).resolve().parent

output = base / "capacity_results"

output.mkdir(exist_ok=True)

# Load saved Sionna MIMO channels

channels = np.load(
    base / "mimo_results"
    / "mimo_channels.npz",
    allow_pickle=False
)

bandwidth = float(
    channels["bandwidth_hz"]
)

temperature = 290

noise_figure_db = 7

boltzmann = 1.380649e-23

noise_power = (
    boltzmann
    * temperature
    * bandwidth
    * 10**(noise_figure_db/10)
)

print(
    f"Bandwidth: {bandwidth/1e6:.1f} MHz"
)

print(
    f"Receiver noise power: "
    f"{10*np.log10(noise_power)+30:.2f} dBm"
)

# ==========================================
# 2. MIMO CAPACITY CALCULATION
# ==========================================

def calculate_capacity(H, power_dbm):

    # Convert transmit power into watts
    power_watts = 10**(
        (power_dbm-30)/10
    )

    num_tx = H.shape[-1]

    # Singular values of channel matrices
    singular_values = np.linalg.svd(
        H,
        compute_uv=False
    )

    # Equal power spatial transmission
    mode_snr = (
        (power_watts / num_tx)
        * singular_values**2
        / noise_power
    )

    spectral_efficiency = np.mean(
        np.sum(
            np.log2(1 + mode_snr),
            axis=1
        )
    )

    equal_power_capacity = (
        spectral_efficiency
        * bandwidth
        / 1e6
    )

    # Ideal strongest-mode beamforming
    beamforming_snr = (
        power_watts
        * singular_values[:, 0]**2
        / noise_power
    )

    beamforming_efficiency = np.mean(
        np.log2(1 + beamforming_snr)
    )

    beamforming_capacity = (
        beamforming_efficiency
        * bandwidth
        / 1e6
    )

    return (
        spectral_efficiency,
        equal_power_capacity,
        beamforming_capacity
    )


# ==========================================
# 3. COMPARE TRANSMIT POWER LEVELS
# ==========================================

power_levels = [20, 25, 30, 35, 40]

configurations = [
    "1x1",
    "2x2",
    "4x4"
]

results = []

for configuration in configurations:

    H = channels[
        f"H_{configuration}"
    ]

    for power in power_levels:

        efficiency, capacity, beam_capacity = (
            calculate_capacity(
                H,
                power
            )
        )

        results.append({
            "Configuration": configuration,
            "Power_dBm": power,
            "Spectral_Efficiency": efficiency,
            "Equal_Power_Capacity_Mbps": capacity,
            "Beamforming_Capacity_Mbps": beam_capacity
        })

        print(
            f"{configuration} | "
            f"{power} dBm | "
            f"Capacity: {capacity:.2f} Mbps | "
            f"Beamforming: {beam_capacity:.2f} Mbps"
        )


# ==========================================
# 4. SAVE RESEARCH RESULTS
# ==========================================

results = pd.DataFrame(results)

results.to_csv(
    output / "capacity_results.csv",
    index=False
)

# Compare at 40 dBm
final = results[
    results.Power_dBm == 40
]

print("\nFINAL RESULTS AT 40 dBm")

print(final.to_string(index=False))

# ==========================================
# 5. CAPACITY VERSUS TRANSMIT POWER
# ==========================================

plt.figure(figsize=(9, 6))

for configuration in configurations:

    frame = results[
        results.Configuration
        == configuration
    ]

    plt.plot(
        frame.Power_dBm,
        frame.Equal_Power_Capacity_Mbps,
        marker="o",
        label=configuration
    )

plt.xlabel("Transmit Power (dBm)")

plt.ylabel("Theoretical Capacity (Mbps)")

plt.title("MIMO Capacity vs Transmit Power")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    output / "capacity_vs_power.png",
    dpi=200
)

# ==========================================
# 6. SPECTRAL EFFICIENCY COMPARISON
# ==========================================

plt.figure(figsize=(8, 5))

bars = plt.bar(
    final.Configuration,
    final.Spectral_Efficiency,
    color=["orange", "royalblue", "green"]
)

plt.bar_label(
    bars,
    fmt="%.2f"
)

plt.ylabel("Spectral Efficiency (bits/s/Hz)")

plt.title("MIMO Spectral Efficiency at 40 dBm")

plt.tight_layout()

plt.savefig(
    output / "spectral_efficiency.png",
    dpi=200
)

# ==========================================
# 7. BEAMFORMING CAPACITY COMPARISON
# ==========================================

final.plot(
    x="Configuration",
    y=[
        "Equal_Power_Capacity_Mbps",
        "Beamforming_Capacity_Mbps"
    ],
    kind="bar",
    figsize=(9, 6),
    color=["royalblue", "green"]
)

plt.ylabel("Theoretical Capacity (Mbps)")

plt.title("Spatial Transmission vs Beamforming")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(
    output / "beamforming_capacity.png",
    dpi=200
)

print("\nCapacity analysis completed!")

plt.show()
