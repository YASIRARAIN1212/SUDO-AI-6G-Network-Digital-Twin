
import matplotlib.pyplot as plt
import sionna.rt as rt
from pathlib import Path

# ==========================================
# 1. CREATE OUTPUT FOLDER
# ==========================================

output = Path(__file__).resolve().parent / "results"
output.mkdir(exist_ok=True)

# ==========================================
# 2. LOAD REALISTIC 3D CITY
# ==========================================

scene = rt.load_scene(rt.scene.munich)
scene.frequency = 3.5e9

print("3D city loaded successfully!")

# ==========================================
# 3. CONFIGURE ANTENNAS
# ==========================================

scene.tx_array = rt.PlanarArray(
    num_rows=1,
    num_cols=1,
    pattern="iso",
    polarization="V"
)

scene.rx_array = scene.tx_array

# ==========================================
# 4. CREATE NETWORK TOWER
# ==========================================

tower = rt.Transmitter(
    name="Base_Station_1",
    position=[8.5, 21, 30],
    power_dbm=40,
    display_radius=4
)

scene.add(tower)

# ==========================================
# 5. WIRELESS COVERAGE SIMULATION
# ==========================================

solver = rt.RadioMapSolver()

radio_map = solver(
    scene,
    max_depth=5,
    samples_per_tx=5*10**6,
    cell_size=(5, 5),
    center=[0, 0, 1.5],
    size=[400, 400],
    orientation=[0, 0, 0]
)

print("Signal coverage calculated!")

# ==========================================
# 6. SAVE SCIENTIFIC COVERAGE GRAPH
# ==========================================

fig = radio_map.show(
    metric="rss",
    vmin=-100,
    vmax=-30
)

fig.savefig(
    output / "city_coverage.png",
    dpi=200
)

# ==========================================
# 7. CREATE TOP-DOWN CITY MAP
# ==========================================

top_camera = rt.Camera(
    position=[0, -1, 550],
    look_at=[0, 0, 0]
)

scene.render_to_file(
    camera=top_camera,
    filename=str(output / "smart_city_map.png"),
    radio_map=radio_map,
    rm_metric="rss",
    rm_vmin=-100,
    rm_vmax=-30,
    resolution=(1200, 1200),
    num_samples=32,
    show_devices=True
)

print("Top-down city map generated!")

# ==========================================
# 8. CREATE 3D CITY VIEW
# ==========================================

city_camera = rt.Camera(
    position=[250, -250, 220],
    look_at=[0, 0, 0]
)

scene.render_to_file(
    camera=city_camera,
    filename=str(output / "city_3d.png"),
    radio_map=radio_map,
    rm_metric="rss",
    rm_vmin=-100,
    rm_vmax=-30,
    resolution=(1200, 900),
    num_samples=32,
    show_devices=True
)

print("3D city view generated!")

# ==========================================
# 9. SIMULATION COMPLETE
# ==========================================

print("Simulation completed successfully!")
print("Results saved in:", output)

plt.show()
