from pathlib import Path
from itertools import combinations

import json
import time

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

BASE = Path(__file__).resolve().parent

OUTPUT = BASE / "geo_results"

FREQUENCY = 3.5e9
BANDWIDTH = 20e6
TEMPERATURE = 290.0

POWER_DBM = 40

AREA_SIZE = 400
CELL_SIZE = 5

RSS_THRESHOLD = -95
SINR_THRESHOLD = 0

SCREENING_SAMPLES = 10**6
VERIFICATION_SAMPLES = 2 * 10**6

BOLTZMANN = 1.380649e-23

NOISE_POWER = (
    BOLTZMANN
    * TEMPERATURE
    * BANDWIDTH
)

start_time = time.perf_counter()

print("Starting geographic tower optimization...")


# ==========================================
# 2. LOAD GEOGRAPHICAL DATA
# ==========================================

with open(
    OUTPUT / "geo_metadata.json",
    "r",
    encoding="utf-8"
) as file:

    metadata = json.load(file)


buildings = metadata["buildings"]

inverse = Transformer.from_crs(
    metadata["crs"],
    "EPSG:4326",
    always_xy=True
)


def local_to_gps(x, y):

    lon, lat = inverse.transform(
        x + metadata["origin_x"],
        y + metadata["origin_y"]
    )

    return float(lat), float(lon)


# ==========================================
# 3. CANDIDATE TOWER POSITIONS
# ==========================================

candidates = []

# Preserve previous baseline tower positions

for tower in metadata["towers"]:

    candidates.append((
        float(tower["x"]),
        float(tower["y"]),
        float(tower["z"])
    ))


# New potential tower locations

extra_candidates = [
    (-130.0, -130.0, 50.0),
    (-130.0, 130.0, 50.0),
    (130.0, -130.0, 50.0),
    (130.0, 130.0, 50.0),
    (0.0, -140.0, 50.0),
    (0.0, 140.0, 50.0)
]

candidates.extend(extra_candidates)

baseline_pair = (0, 1)


# ==========================================
# 4. PREPARE BUILDING GEOMETRY
# ==========================================

building_geometry = []

for building in buildings:

    polygon = Polygon(
        building["footprint"]
    )

    if polygon.is_valid:

        building_geometry.append((
            polygon,
            float(building["height"])
        ))


city_geometry = prep(
    unary_union([
        polygon
        for polygon, height
        in building_geometry
    ])
)


def valid_tower(position):

    x, y, z = position

    point = Point(x, y)

    for polygon, height in building_geometry:

        if polygon.covers(point):

            if z <= height:

                return False

    return True


eligible = []

for index, position in enumerate(candidates):

    if valid_tower(position):

        eligible.append(index)

    else:

        print(
            f"Candidate {index + 1} "
            "is inside a building."
        )


if 0 not in eligible or 1 not in eligible:

    raise RuntimeError(
        "A baseline tower is inside a building. "
        "Check its position in geo_metadata.json."
    )


# ==========================================
# 5. RADIO MAP SIMULATION FUNCTION
# ==========================================

def simulate_sites(site_indices, samples, seed):

    scene = load_scene(
        str(OUTPUT / "real_city.xml")
    )

    scene.frequency = FREQUENCY

    scene.bandwidth = BANDWIDTH

    scene.temperature = TEMPERATURE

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

    for index in site_indices:

        x, y, z = candidates[index]

        tower = Transmitter(
            name=f"site_{index}",
            position=[
                float(x),
                float(y),
                float(z)
            ],
            power_dbm=POWER_DBM
        )

        scene.add(tower)

    solver = RadioMapSolver()

    radio_map = solver(
        scene=scene,
        max_depth=5,
        center=[0.0, 0.0, 1.5],
        orientation=[0.0, 0.0, 0.0],
        size=[AREA_SIZE, AREA_SIZE],
        cell_size=[CELL_SIZE, CELL_SIZE],
        samples_per_tx=samples,
        seed=seed
    )

    rss = np.asarray(
        radio_map.rss.numpy(),
        dtype=np.float64
    )

    centers = np.asarray(
        radio_map.cell_centers.numpy(),
        dtype=np.float64
    )

    maps = {
        index: rss[row]
        for row, index in enumerate(site_indices)
    }

    return maps, centers


# ==========================================
# 6. OUTDOOR COVERAGE MASK
# ==========================================

def get_outdoor_mask(centers):

    ny, nx = centers.shape[:2]

    mask = np.ones(
        (ny, nx),
        dtype=bool
    )

    for row in range(ny):

        for col in range(nx):

            x, y, z = centers[row, col]

            if city_geometry.covers(
                Point(float(x), float(y))
            ):

                mask[row, col] = False

    return mask


# ==========================================
# 7. EVALUATE TWO-TOWER CONFIGURATION
# ==========================================

def evaluate_pair(pair, maps, outdoor):

    power1 = maps[pair[0]]

    power2 = maps[pair[1]]

    # Strongest received power is serving signal

    signal = np.maximum(
        power1,
        power2
    )

    # Other active tower causes interference

    interference = np.minimum(
        power1,
        power2
    )

    sinr_linear = signal / (
        interference + NOISE_POWER
    )

    rss_dbm = (
        10 * np.log10(
            np.maximum(signal, 1e-30)
        ) + 30
    )

    sinr_db = 10 * np.log10(
        np.maximum(sinr_linear, 1e-30)
    )

    valid_signal = (
        (signal > 0)
        & np.isfinite(signal)
        & np.isfinite(sinr_db)
    )

    rss_ok = (
        valid_signal
        & (rss_dbm >= RSS_THRESHOLD)
    )

    sinr_ok = (
        valid_signal
        & (sinr_db >= SINR_THRESHOLD)
    )

    joint = rss_ok & sinr_ok & outdoor

    total = int(np.sum(outdoor))

    if total == 0:

        raise RuntimeError(
            "No outdoor cells found."
        )

    result = {
        "Tower_1": pair[0] + 1,
        "Tower_2": pair[1] + 1,

        "RSS_Coverage": (
            100 * np.sum(rss_ok & outdoor)
            / total
        ),

        "SINR_Coverage": (
            100 * np.sum(sinr_ok & outdoor)
            / total
        ),

        "Joint_Coverage": (
            100 * np.sum(joint)
            / total
        )
    }

    return result, joint


# ==========================================
# 8. SCREEN ALL CANDIDATE TOWERS
# ==========================================

print("\nSimulating candidate tower locations...")

screening_maps, centers = simulate_sites(
    eligible,
    SCREENING_SAMPLES,
    seed=42
)

outdoor = get_outdoor_mask(centers)

pairs = list(
    combinations(eligible, 2)
)

print("Eligible candidates:", len(eligible))
print("Configurations:", len(pairs))

results = []

for number, pair in enumerate(pairs, 1):

    result, coverage = evaluate_pair(
        pair,
        screening_maps,
        outdoor
    )

    results.append(result)

    print(
        f"Scenario {number}/{len(pairs)} | "
        f"Joint coverage: "
        f"{result['Joint_Coverage']:.2f}%"
    )


ranking = pd.DataFrame(results)

ranking = ranking.sort_values(
    "Joint_Coverage",
    ascending=False
).reset_index(drop=True)

ranking.to_csv(
    OUTPUT / "geo_optimization_ranking.csv",
    index=False
)

print("\nTOP 5 SCREENING RESULTS")

print(
    ranking.head(5).to_string(index=False)
)


# ==========================================
# 9. SELECT TOP CONFIGURATIONS
# ==========================================

finalists = [baseline_pair]

for _, row in ranking.head(3).iterrows():

    pair = (
        int(row["Tower_1"]) - 1,
        int(row["Tower_2"]) - 1
    )

    if pair not in finalists:

        finalists.append(pair)


verification_sites = sorted(
    set(
        index
        for pair in finalists
        for index in pair
    )
)


# ==========================================
# 10. ADDITIONAL RAY-TRACING VERIFICATION
# ==========================================

print("\nVerifying best configurations...")

verified_maps, verified_centers = simulate_sites(
    verification_sites,
    VERIFICATION_SAMPLES,
    seed=43
)

verified_outdoor = get_outdoor_mask(
    verified_centers
)

verified_results = []

verified_masks = {}

for pair in finalists:

    result, mask = evaluate_pair(
        pair,
        verified_maps,
        verified_outdoor
    )

    verified_results.append(result)

    verified_masks[pair] = mask

    print(
        f"Tower {pair[0] + 1} + "
        f"Tower {pair[1] + 1}: "
        f"{result['Joint_Coverage']:.2f}%"
    )


verified_ranking = pd.DataFrame(
    verified_results
).sort_values(
    "Joint_Coverage",
    ascending=False,
    kind="stable"
).reset_index(drop=True)

verified_ranking.to_csv(
    OUTPUT / "geo_verified_ranking.csv",
    index=False
)


# ==========================================
# 11. SELECT FINAL BEST NETWORK
# ==========================================

best = verified_ranking.iloc[0]

best_pair = (
    int(best["Tower_1"]) - 1,
    int(best["Tower_2"]) - 1
)

baseline_result, baseline_mask = evaluate_pair(
    baseline_pair,
    verified_maps,
    verified_outdoor
)

best_mask = verified_masks[best_pair]

baseline_coverage = float(
    baseline_result["Joint_Coverage"]
)

best_coverage = float(
    best["Joint_Coverage"]
)

improvement = (
    best_coverage - baseline_coverage
)


# ==========================================
# 12. GENERATE OPTIMIZED MAP
# ==========================================

print("\nGenerating optimization map...")

network_map = folium.Map(
    location=[
        metadata["latitude"],
        metadata["longitude"]
    ],
    zoom_start=17,
    tiles="OpenStreetMap"
)

baseline_layer = folium.FeatureGroup(
    name="Baseline Towers",
    show=False
)

optimized_layer = folium.FeatureGroup(
    name="Optimized Towers",
    show=True
)

candidate_layer = folium.FeatureGroup(
    name="Candidate Locations",
    show=True
)

coverage_layer = folium.FeatureGroup(
    name="Optimized Coverage",
    show=True
)

change_layer = folium.FeatureGroup(
    name="Coverage Improvement",
    show=False
)


# ==========================================
# 13. ADD CANDIDATE LOCATIONS
# ==========================================

for index in eligible:

    x, y, z = candidates[index]

    lat, lon = local_to_gps(x, y)

    folium.CircleMarker(
        location=[lat, lon],
        radius=6,
        color="#475569",
        fill=True,
        fill_opacity=0.8,
        tooltip=f"Candidate {index + 1}"
    ).add_to(candidate_layer)


# ==========================================
# 14. ADD BASELINE TOWERS
# ==========================================

for index in baseline_pair:

    x, y, z = candidates[index]

    lat, lon = local_to_gps(x, y)

    folium.Marker(
        location=[lat, lon],
        tooltip=f"Baseline Tower {index + 1}",
        icon=folium.Icon(
            color="red",
            icon="signal"
        )
    ).add_to(baseline_layer)


# ==========================================
# 15. ADD OPTIMIZED TOWERS
# ==========================================

for index in best_pair:

    x, y, z = candidates[index]

    lat, lon = local_to_gps(x, y)

    folium.Marker(
        location=[lat, lon],

        tooltip=f"Optimized Tower {index + 1}",

        popup=(
            f"Tower {index + 1}<br>"
            f"Height: {z} m<br>"
            f"Power: {POWER_DBM} dBm"
        ),

        icon=folium.Icon(
            color="green",
            icon="signal"
        )
    ).add_to(optimized_layer)


# ==========================================
# 16. CREATE COVERAGE POLYGONS
# ==========================================

ny, nx = best_mask.shape

half = CELL_SIZE / 2

features = []

for row in range(ny):

    for col in range(nx):

        if not verified_outdoor[row, col]:

            continue

        x, y, z = verified_centers[row, col]

        baseline_ok = bool(
            baseline_mask[row, col]
        )

        optimized_ok = bool(
            best_mask[row, col]
        )

        coverage_color = (
            "#16a34a" if optimized_ok
            else "#dc2626"
        )

        if optimized_ok and not baseline_ok:

            change_color = "#16a34a"
            status = "Newly covered"

        elif baseline_ok and not optimized_ok:

            change_color = "#dc2626"
            status = "Coverage lost"

        elif optimized_ok and baseline_ok:

            change_color = "#94a3b8"
            status = "Coverage retained"

        else:

            change_color = "#475569"
            status = "Still uncovered"

        corners = [
            (x - half, y - half),
            (x + half, y - half),
            (x + half, y + half),
            (x - half, y + half),
            (x - half, y - half)
        ]

        coordinates = []

        for cx, cy in corners:

            lat, lon = local_to_gps(
                float(cx),
                float(cy)
            )

            coordinates.append([lon, lat])

        features.append({
            "type": "Feature",

            "geometry": {
                "type": "Polygon",
                "coordinates": [coordinates]
            },

            "properties": {
                "Coverage": (
                    "Covered" if optimized_ok
                    else "Uncovered"
                ),
                "Change": status,
                "coverage_color": coverage_color,
                "change_color": change_color
            }
        })


coverage_data = {
    "type": "FeatureCollection",
    "features": features
}


def map_style(feature, key):

    return {
        "fillColor": feature["properties"][key],
        "color": feature["properties"][key],
        "weight": 0,
        "fillOpacity": 0.6
    }


folium.GeoJson(
    coverage_data,

    style_function=lambda feature:
        map_style(feature, "coverage_color"),

    tooltip=folium.GeoJsonTooltip(
        fields=["Coverage", "Change"]
    )

).add_to(coverage_layer)


folium.GeoJson(
    coverage_data,

    style_function=lambda feature:
        map_style(feature, "change_color"),

    tooltip=folium.GeoJsonTooltip(
        fields=["Change"]
    )

).add_to(change_layer)


# ==========================================
# 17. MAP LAYERS AND STATISTICS
# ==========================================

coverage_layer.add_to(network_map)

change_layer.add_to(network_map)

candidate_layer.add_to(network_map)

baseline_layer.add_to(network_map)

optimized_layer.add_to(network_map)

folium.LayerControl(
    collapsed=False
).add_to(network_map)


legend = f"""
<div style="
    position: fixed;
    bottom: 30px;
    left: 30px;
    width: 255px;
    background: white;
    padding: 15px;
    border: 1px solid #aaa;
    border-radius: 8px;
    z-index: 9999;
">

<b>Geographic Network Optimization</b>

<hr>

Baseline: {baseline_coverage:.2f}%<br>

Optimized: {best_coverage:.2f}%<br>

Improvement: {improvement:.2f} pp<br>

<hr>

<b>Optimized coverage</b><br>

<span style="color:green">■</span>
Covered<br>

<span style="color:red">■</span>
Uncovered<br>

<hr>

<b>Coverage improvement layer</b><br>

<span style="color:green">■</span>
New coverage<br>

<span style="color:red">■</span>
Lost coverage<br>

<span style="color:#94a3b8">■</span>
Retained coverage<br>

<span style="color:#475569">■</span>
Still uncovered

</div>
"""

network_map.get_root().html.add_child(
    folium.Element(legend)
)


# ==========================================
# 18. SAVE OPTIMIZATION RESULTS
# ==========================================

network_map.save(
    str(OUTPUT / "geo_optimized_map.html")
)

elapsed = time.perf_counter() - start_time

summary = {
    "candidate_count": len(eligible),

    "configurations_tested": len(pairs),

    "baseline_coverage": baseline_coverage,

    "optimized_coverage": best_coverage,

    "improvement_pp": improvement,

    "best_tower_1": best_pair[0] + 1,

    "best_tower_2": best_pair[1] + 1,

    "tower_1_position":
        list(candidates[best_pair[0]]),

    "tower_2_position":
        list(candidates[best_pair[1]]),

    "frequency_hz": FREQUENCY,

    "power_dbm_per_tower": POWER_DBM,

    "rss_threshold_dbm": RSS_THRESHOLD,

    "sinr_threshold_db": SINR_THRESHOLD,

    "runtime_seconds": elapsed
}


with open(
    OUTPUT / "geo_optimization_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(summary, file, indent=4)


# ==========================================
# 19. FINAL RESULTS
# ==========================================

print("\n" + "=" * 45)

print("FINAL GEOGRAPHIC OPTIMIZATION RESULTS")

print("=" * 45)

print("Configurations tested:", len(pairs))

print("Best Tower 1:", best_pair[0] + 1)

print("Best Tower 2:", best_pair[1] + 1)

print(
    f"Baseline Coverage: "
    f"{baseline_coverage:.2f}%"
)

print(
    f"Optimized Coverage: "
    f"{best_coverage:.2f}%"
)

print(
    f"Improvement: {improvement:.2f} pp"
)

print(f"Runtime: {elapsed:.2f} seconds")

print("\nGeographic optimization completed!")

print(
    "\nOpen: http://localhost:8000/"
    "geo_optimized_map.html"
)