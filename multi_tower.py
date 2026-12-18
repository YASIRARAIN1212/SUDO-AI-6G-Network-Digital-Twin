
import sionna.rt as rt
import numpy as np
import matplotlib.pyplot as plt
import csv
from pathlib import Path

output = Path(__file__).parent / "results"
output.mkdir(exist_ok=True)

# Network configurations
positions = [
    [8.5, 21, 40],
    [-65, -50, 40],
    [60, 0, 40]
]


def simulate(tower_count):

    print(f"Simulating {tower_count} tower(s)...")

    scene = rt.load_scene(rt.scene.munich)
    scene.frequency = 3.5e9

    scene.tx_array = rt.PlanarArray(
        num_rows=1,
        num_cols=1,
        pattern="iso",
        polarization="V"
    )

    scene.rx_array = scene.tx_array

    # Equal total transmit power
    tower_power = 40 - 10 * np.log10(tower_count)

    # Add network towers
    for i in range(tower_count):

        tower = rt.Transmitter(
            name=f"Tower_{i+1}",
            position=positions[i],
            power_dbm=tower_power
        )

        scene.add(tower)

    # Run simulation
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

    # Calculate best received signal
    rss = np.asarray(radio_map.rss)
    best_rss = np.max(rss, axis=0)

    # Calculate grid coverage
    threshold = 10**((-80 - 30) / 10)

    coverage = np.mean(
        best_rss >= threshold
    ) * 100

    # Save coverage image
    fig = radio_map.show(
        metric="rss",
        tx=None,
        vmin=-100,
        vmax=-30
    )

    fig.savefig(
        output / f"{tower_count}_tower_coverage.png",
        dpi=200
    )

    plt.close(fig)

    print(f"Coverage: {coverage:.2f}%")

    return coverage


# Compare network configurations
results = []

for count in [1, 2, 3]:

    coverage = simulate(count)
    results.append(coverage)


# Save numerical results
with open(
    output / "network_results.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Number_of_Towers",
        "Coverage_Percentage"
    ])

    for i, coverage in enumerate(results):

        writer.writerow([i+1, coverage])


# Create comparison chart
plt.figure(figsize=(8, 5))

bars = plt.bar(
    ["1 Tower", "2 Towers", "3 Towers"],
    results,
    color=["orange", "royalblue", "green"]
)

plt.bar_label(bars, fmt="%.2f%%")

plt.title("Network Coverage Comparison")
plt.ylabel("Grid Coverage (%)")
plt.ylim(0, 110)

plt.savefig(
    output / "network_comparison.png",
    dpi=200
)

print("All simulations completed successfully!")
print("Results saved in:", output)

plt.show()
