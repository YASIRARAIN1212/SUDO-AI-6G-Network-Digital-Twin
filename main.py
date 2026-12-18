
import matplotlib.pyplot as plt
from sionna.rt import (
    load_scene,
    PlanarArray,
    Transmitter,
    RadioMapSolver
)

# Create simulation environment
scene = load_scene()
scene.frequency = 3.5e9

# Configure antennas
scene.tx_array = PlanarArray(
    num_rows=1,
    num_cols=1,
    pattern="iso",
    polarization="V"
)

scene.rx_array = scene.tx_array

# Create virtual network tower
tower = Transmitter(
    name="tower_1",
    position=[0, 0, 25],
    power_dbm=40
)

scene.add(tower)

# Calculate signal coverage
solver = RadioMapSolver()

radio_map = solver(
    scene,
    max_depth=3,
    samples_per_tx=10**6,
    cell_size=(5, 5),
    center=[0, 0, 1.5],
    size=[400, 400],
    orientation=[0, 0, 0]
)

# Visualize results
radio_map.show(metric="rss")
plt.savefig("coverage_map.png", dpi=200)
plt.show()

print("Simulation completed successfully!")
