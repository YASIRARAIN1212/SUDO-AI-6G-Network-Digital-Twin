from pathlib import Path
import json

import numpy as np
import pandas as pd
import folium

from pyproj import Transformer

from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
from shapely.prepared import prep

from sionna.rt import (
    load_scene,
    PlanarArray,
    Transmitter,
    RadioMapSolver
)


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

OUTPUT = BASE_DIR / "geo_results"

SCENE_FILE = OUTPUT / "real_city.xml"

METADATA_FILE = OUTPUT / "geo_metadata.json"

FREQUENCY = 3.5e9

BANDWIDTH = 20e6

TX_POWER = 40

AREA_SIZE = 400

CELL_SIZE = 5

RSS_THRESHOLD = -95

SINR_THRESHOLD = 0

SAMPLES = 10**6

print("Starting geographic coverage simulation...")


# ==========================================
# 2. LOAD GEOGRAPHICAL METADATA
# ==========================================

with open(
    METADATA_FILE,
    "r",
    encoding="utf-8"
) as file:

    metadata = json.load(file)


LAT = metadata["latitude"]

LON = metadata["longitude"]

ORIGIN_X = metadata["origin_x"]

ORIGIN_Y = metadata["origin_y"]

towers = metadata["towers"]

buildings = metadata["buildings"]


inverse = Transformer.from_crs(
    metadata["crs"],
    "EPSG:4326",
    always_xy=True
)


def local_to_gps(x, y):

    lon, lat = inverse.transform(
        x + ORIGIN_X,
        y + ORIGIN_Y
    )

    return float(lat), float(lon)


# ==========================================
# 3. LOAD REAL CITY SCENE
# ==========================================

print("Loading real city environment...")

scene = load_scene(str(SCENE_FILE))

scene.frequency = FREQUENCY

scene.bandwidth = BANDWIDTH

scene.temperature = 290.0


# ==========================================
# 4. CONFIGURE ANTENNAS
# ==========================================

scene.tx_array = PlanarArray(
    num_rows=1,
    num_cols=1,
    pattern="iso",
    polarization="V"
)

scene.rx_array = PlanarArray(
    num_rows=1,
    num_cols=1,
    pattern="iso",
    polarization="V"
)


# ==========================================
# 5. CREATE VIRTUAL NETWORK TOWERS
# ==========================================

for index, tower_info in enumerate(towers):

    tower = Transmitter(
        name=f"tower_{index + 1}",
        position=[
            float(tower_info["x"]),
            float(tower_info["y"]),
            float(tower_info["z"])
        ],
        power_dbm=TX_POWER
    )

    scene.add(tower)

    print(f"Tower {index + 1} added.")


# ==========================================
# 6. COMPUTE RADIO MAP
# ==========================================

print("Running Sionna ray tracing...")

solver = RadioMapSolver()

radio_map = solver(
    scene=scene,
    max_depth=5,
    center=[0.0, 0.0, 1.5],
    orientation=[0.0, 0.0, 0.0],
    size=[AREA_SIZE, AREA_SIZE],
    cell_size=[CELL_SIZE, CELL_SIZE],
    samples_per_tx=SAMPLES,
    seed=42
)

print("Ray tracing completed!")


# ==========================================
# 7. EXTRACT RSS AND SINR
# ==========================================

rss_linear = np.asarray(
    radio_map.rss.numpy(),
    dtype=np.float64
)

sinr_linear = np.asarray(
    radio_map.sinr.numpy(),
    dtype=np.float64
)

centers = np.asarray(
    radio_map.cell_centers.numpy(),
    dtype=np.float64
)

print("RSS shape:", rss_linear.shape)

print("SINR shape:", sinr_linear.shape)

print("Cell center shape:", centers.shape)


# ==========================================
# 8. SELECT BEST SERVING TOWER
# ==========================================

best_tower = np.argmax(
    rss_linear,
    axis=0
)

best_rss_linear = np.max(
    rss_linear,
    axis=0
)

best_sinr_linear = np.take_along_axis(
    sinr_linear,
    best_tower[None, :, :],
    axis=0
)[0]


# Convert RSS from watts to dBm

best_rss = 10 * np.log10(
    np.maximum(best_rss_linear, 1e-30)
) + 30


# Convert SINR to dB

best_sinr = 10 * np.log10(
    np.maximum(best_sinr_linear, 1e-30)
)

valid_signal = (
    (best_rss_linear > 0)
    & np.isfinite(best_rss_linear)
    & np.isfinite(best_sinr_linear)
)

best_rss[~valid_signal] = np.nan

best_sinr[~valid_signal] = np.nan


# ==========================================
# 9. IDENTIFY OUTDOOR CELLS
# ==========================================

print("Identifying outdoor measurement cells...")

building_polygons = []

for building in buildings:

    polygon = Polygon(
        building["footprint"]
    )

    if polygon.is_valid:

        building_polygons.append(polygon)


city_geometry = prep(
    unary_union(building_polygons)
)

ny, nx = best_rss.shape

outdoor = np.ones(
    (ny, nx),
    dtype=bool
)

for row in range(ny):

    for col in range(nx):

        x, y, z = centers[row, col]

        if city_geometry.covers(
            Point(float(x), float(y))
        ):

            outdoor[row, col] = False


# ==========================================
# 10. COVERAGE CALCULATION
# ==========================================

rss_covered = (
    valid_signal
    & (best_rss >= RSS_THRESHOLD)
)

sinr_covered = (
    valid_signal
    & (best_sinr >= SINR_THRESHOLD)
)

joint_covered = (
    rss_covered
    & sinr_covered
)

total_outdoor = int(
    np.sum(outdoor)
)

if total_outdoor == 0:

    raise RuntimeError(
        "No outdoor cells found."
    )


def coverage_percentage(mask):

    return (
        100.0
        * np.sum(mask & outdoor)
        / total_outdoor
    )


rss_coverage = coverage_percentage(
    rss_covered
)

sinr_coverage = coverage_percentage(
    sinr_covered
)

joint_coverage = coverage_percentage(
    joint_covered
)

dead_zone_percentage = 100 - joint_coverage


# ==========================================
# 11. CREATE INTERACTIVE GEOGRAPHICAL MAP
# ==========================================

print("Generating interactive coverage map...")

coverage_map = folium.Map(
    location=[LAT, LON],
    zoom_start=17,
    tiles="OpenStreetMap"
)

rss_layer = folium.FeatureGroup(
    name="RSS Coverage",
    show=False
)

sinr_layer = folium.FeatureGroup(
    name="SINR Coverage",
    show=False
)

joint_layer = folium.FeatureGroup(
    name="Joint Coverage",
    show=True
)

building_layer = folium.FeatureGroup(
    name="Real Buildings",
    show=True
)


# ==========================================
# 12. DEFINE SIGNAL COLORS
# ==========================================

def rss_color(value):

    if not np.isfinite(value):

        return "#64748b"

    if value >= -65:

        return "#16a34a"

    elif value >= -80:

        return "#84cc16"

    elif value >= -95:

        return "#eab308"

    else:

        return "#dc2626"


def sinr_color(value):

    if not np.isfinite(value):

        return "#64748b"

    if value >= 20:

        return "#16a34a"

    elif value >= 10:

        return "#84cc16"

    elif value >= 0:

        return "#eab308"

    else:

        return "#dc2626"


# ==========================================
# 13. GENERATE COVERAGE GRID
# ==========================================

features = []

records = []

half_cell = CELL_SIZE / 2

for row in range(ny):

    for col in range(nx):

        if not outdoor[row, col]:

            continue

        x, y, z = centers[row, col]

        x = float(x)

        y = float(y)

        lat, lon = local_to_gps(x, y)

        rss = float(best_rss[row, col])

        sinr = float(best_sinr[row, col])

        has_signal = bool(valid_signal[row, col])

        covered = bool(joint_covered[row, col])

        tower_id = int(best_tower[row, col]) + 1

        if has_signal:

            tower_name = f"Tower {tower_id}"

            status = (
                "Covered" if covered
                else "Below coverage threshold"
            )

        else:

            tower_name = "None"

            status = "No ray sampled"


        corners = [
            (x - half_cell, y - half_cell),
            (x + half_cell, y - half_cell),
            (x + half_cell, y + half_cell),
            (x - half_cell, y + half_cell),
            (x - half_cell, y - half_cell)
        ]

        coordinates = []

        for corner_x, corner_y in corners:

            c_lat, c_lon = local_to_gps(
                corner_x,
                corner_y
            )

            coordinates.append(
                [c_lon, c_lat]
            )


        features.append({
            "type": "Feature",

            "geometry": {
                "type": "Polygon",
                "coordinates": [coordinates]
            },

            "properties": {
                "RSS": (
                    f"{rss:.2f} dBm"
                    if np.isfinite(rss)
                    else "Unavailable"
                ),

                "SINR": (
                    f"{sinr:.2f} dB"
                    if np.isfinite(sinr)
                    else "Unavailable"
                ),

                "Tower": tower_name,

                "Status": status,

                "rss_color": rss_color(rss),

                "sinr_color": sinr_color(sinr),

                "joint_color": (
                    "#16a34a" if covered
                    else "#dc2626"
                    if has_signal
                    else "#64748b"
                )
            }
        })


        records.append({
            "latitude": lat,
            "longitude": lon,
            "x": x,
            "y": y,
            "rss_dbm": rss,
            "sinr_db": sinr,
            "serving_tower": tower_name,
            "coverage": int(covered),
            "valid_signal": int(has_signal)
        })


geojson_data = {
    "type": "FeatureCollection",
    "features": features
}


# ==========================================
# 14. ADD RSS COVERAGE LAYER
# ==========================================

def layer_style(feature, key):

    return {
        "fillColor": feature["properties"][key],
        "color": feature["properties"][key],
        "weight": 0,
        "fillOpacity": 0.65
    }


def make_tooltip():

    return folium.GeoJsonTooltip(
        fields=[
            "RSS",
            "SINR",
            "Tower",
            "Status"
        ]
    )


folium.GeoJson(
    geojson_data,
    style_function=lambda feature:
        layer_style(feature, "rss_color"),
    tooltip=make_tooltip()
).add_to(rss_layer)


# ==========================================
# 15. ADD SINR COVERAGE LAYER
# ==========================================

folium.GeoJson(
    geojson_data,
    style_function=lambda feature:
        layer_style(feature, "sinr_color"),
    tooltip=make_tooltip()
).add_to(sinr_layer)


# ==========================================
# 16. ADD JOINT COVERAGE LAYER
# ==========================================

folium.GeoJson(
    geojson_data,
    style_function=lambda feature:
        layer_style(feature, "joint_color"),
    tooltip=make_tooltip()
).add_to(joint_layer)


# ==========================================
# 17. ADD REAL BUILDINGS
# ==========================================

for building in buildings:

    points = [
        local_to_gps(x, y)
        for x, y in building["footprint"]
    ]

    folium.Polygon(
        locations=points,
        color="#334155",
        weight=1,
        fill=True,
        fill_color="#94a3b8",
        fill_opacity=0.5,
        tooltip=(
            f'Modelled building height: '
            f'{building["height"]:.1f} m'
        )
    ).add_to(building_layer)


# ==========================================
# 18. ADD NETWORK TOWERS
# ==========================================

for tower in towers:

    lat, lon = local_to_gps(
        tower["x"],
        tower["y"]
    )

    folium.Marker(
        location=[lat, lon],

        tooltip=tower["name"],

        popup=(
            f'{tower["name"]}<br>'
            f'Power: {TX_POWER} dBm<br>'
            f'Height: {tower["z"]} m'
        ),

        icon=folium.Icon(
            color="blue",
            icon="signal"
        )

    ).add_to(coverage_map)


# ==========================================
# 19. ENABLE MAP LAYERS
# ==========================================

rss_layer.add_to(coverage_map)

sinr_layer.add_to(coverage_map)

joint_layer.add_to(coverage_map)

building_layer.add_to(coverage_map)

folium.LayerControl(
    collapsed=False
).add_to(coverage_map)


# ==========================================
# 20. MAP LEGEND AND STATISTICS
# ==========================================

legend = f"""
<div style="
    position: fixed;
    bottom: 30px;
    left: 30px;
    width: 260px;
    background: white;
    border: 1px solid #aaa;
    padding: 15px;
    z-index: 9999;
    font-size: 13px;
    border-radius: 8px;
">

<b>6G Research Digital Twin</b>

<hr>

RSS Coverage: {rss_coverage:.2f}%<br>

SINR Coverage: {sinr_coverage:.2f}%<br>

Joint Coverage: {joint_coverage:.2f}%<br>

Below Threshold: {dead_zone_percentage:.2f}%<br>

<hr>

<b>Joint coverage</b><br>

<span style="color:#16a34a">■</span>
Covered<br>

<span style="color:#dc2626">■</span>
Below threshold<br>

<span style="color:#64748b">■</span>
No ray sampled<br>

<hr>

<b>RSS / SINR layers</b><br>

Green: Excellent<br>
Light Green: Good<br>
Yellow: Acceptable<br>
Red: Poor<br>

<hr>

Frequency: 3.5 GHz<br>
Bandwidth: 20 MHz<br>
Modeled outdoor coverage<br>

</div>
"""

coverage_map.get_root().html.add_child(
    folium.Element(legend)
)


# ==========================================
# 21. SAVE RESULTS
# ==========================================

map_file = OUTPUT / "geographic_coverage.html"

coverage_map.save(str(map_file))

csv_file = OUTPUT / "geographic_coverage.csv"

pd.DataFrame(records).to_csv(
    csv_file,
    index=False
)

geojson_file = OUTPUT / "coverage_cells.geojson"

with open(
    geojson_file,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        geojson_data,
        file
    )


summary = {
    "frequency_hz": FREQUENCY,
    "bandwidth_hz": BANDWIDTH,
    "power_dbm_per_tower": TX_POWER,
    "area_size_m": AREA_SIZE,
    "cell_size_m": CELL_SIZE,
    "samples_per_tx": SAMPLES,
    "rss_threshold_dbm": RSS_THRESHOLD,
    "sinr_threshold_db": SINR_THRESHOLD,
    "total_outdoor_cells": total_outdoor,
    "rss_coverage": float(rss_coverage),
    "sinr_coverage": float(sinr_coverage),
    "joint_coverage": float(joint_coverage),
    "below_threshold_percentage":
        float(dead_zone_percentage)
}

with open(
    OUTPUT / "geographic_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ==========================================
# 22. FINAL RESULTS
# ==========================================

print("\n" + "=" * 45)

print("GEOGRAPHICAL COVERAGE RESULTS")

print("=" * 45)

print("Outdoor Cells:", total_outdoor)

print(f"RSS Coverage: {rss_coverage:.2f}%")

print(f"SINR Coverage: {sinr_coverage:.2f}%")

print(f"Joint Coverage: {joint_coverage:.2f}%")

print(
    f"Below Threshold: "
    f"{dead_zone_percentage:.2f}%"
)

print("\nMap saved to:")

print(map_file)

print("\nOpen in browser:")

print(
    "http://localhost:8000/"
    "geographic_coverage.html"
)

print("\nGeographic simulation completed!")