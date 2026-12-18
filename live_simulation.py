from pathlib import Path
import json
import sys
import time
import uuid
import subprocess

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent

GEO = BASE / "geo_results"

LIVE = GEO / "live_results"

LIVE.mkdir(parents=True, exist_ok=True)


# ==========================================
# 1. LIVE SIMULATION WORKER
# ==========================================

def run_simulation(run_dir):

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

    start = time.perf_counter()

    with open(
        run_dir / "configuration.json",
        encoding="utf-8"
    ) as file:

        config = json.load(file)

    with open(
        GEO / "geo_metadata.json",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    frequency = config["frequency_ghz"] * 1e9

    bandwidth = config["bandwidth_mhz"] * 1e6

    power = config["power_dbm"]

    array_size = config["array_size"]

    cell_size = config["cell_size"]

    rss_threshold = config["rss_threshold"]

    sinr_threshold = config["sinr_threshold"]

    towers = config["towers"]


    # ======================================
    # 2. GPS COORDINATE TRANSFORMATION
    # ======================================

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


    # ======================================
    # 3. PREPARE BUILDING GEOMETRY
    # ======================================

    building_polygons = []

    for building in metadata["buildings"]:

        polygon = Polygon(
            building["footprint"]
        )

        if polygon.is_valid:

            building_polygons.append((
                polygon,
                building["height"]
            ))

    for tower in towers:

        point = Point(
            tower["x"],
            tower["y"]
        )

        for polygon, height in building_polygons:

            if polygon.covers(point):

                if tower["z"] <= height:

                    raise ValueError(
                        f'{tower["name"]} is inside '
                        f'a building. Increase tower '
                        f'height or change its position.'
                    )

    outdoor_geometry = prep(
        unary_union([
            polygon
            for polygon, height
            in building_polygons
        ])
    )


    # ======================================
    # 4. LOAD SIONNA SCENE
    # ======================================

    print(
        "Loading real geographic scene...",
        flush=True
    )

    scene = load_scene(
        str(GEO / "real_city.xml")
    )

    scene.frequency = frequency

    scene.bandwidth = bandwidth

    scene.temperature = 290.0


    # ======================================
    # 5. CONFIGURE ANTENNA ARRAYS
    # ======================================

    scene.tx_array = PlanarArray(
        num_rows=array_size,
        num_cols=array_size,
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern="iso",
        polarization="V"
    )

    scene.rx_array = PlanarArray(
        num_rows=1,
        num_cols=1,
        pattern="iso",
        polarization="V"
    )


    # ======================================
    # 6. CONFIGURE TRANSMITTERS
    # ======================================

    for index, tower in enumerate(towers):

        transmitter = Transmitter(
            name=f"tower_{index + 1}",

            position=[
                float(tower["x"]),
                float(tower["y"]),
                float(tower["z"])
            ],

            power_dbm=float(power)
        )

        scene.add(transmitter)


    # ======================================
    # 7. RUN RADIO MAP SOLVER
    # ======================================

    print(
        "Running electromagnetic ray tracing...",
        flush=True
    )

    solver = RadioMapSolver()

    radio_map = solver(
        scene=scene,
        max_depth=config["max_depth"],
        center=[0.0, 0.0, 1.5],
        orientation=[0.0, 0.0, 0.0],
        size=[400, 400],
        cell_size=[
            cell_size,
            cell_size
        ],
        samples_per_tx=config["samples"],
        seed=config["seed"]
    )


    # ======================================
    # 8. EXTRACT RADIO MAP RESULTS
    # ======================================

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

    best_tower = np.argmax(
        rss_linear,
        axis=0
    )

    strongest_rss = np.max(
        rss_linear,
        axis=0
    )

    strongest_sinr = np.take_along_axis(
        sinr_linear,
        best_tower[None, :, :],
        axis=0
    )[0]

    rss_dbm = (
        10 * np.log10(
            np.maximum(strongest_rss, 1e-30)
        ) + 30
    )

    sinr_db = 10 * np.log10(
        np.maximum(strongest_sinr, 1e-30)
    )

    valid_signal = (
        (strongest_rss > 0)
        & np.isfinite(strongest_rss)
        & np.isfinite(strongest_sinr)
    )


    # ======================================
    # 9. COVERAGE MASKS
    # ======================================

    rss_ok = (
        valid_signal
        & (rss_dbm >= rss_threshold)
    )

    sinr_ok = (
        valid_signal
        & (sinr_db >= sinr_threshold)
    )

    joint_ok = rss_ok & sinr_ok

    ny, nx = rss_dbm.shape

    outdoor = np.ones(
        (ny, nx),
        dtype=bool
    )

    for row in range(ny):

        for col in range(nx):

            x, y, z = centers[row, col]

            if outdoor_geometry.covers(
                Point(float(x), float(y))
            ):

                outdoor[row, col] = False

    total_outdoor = int(
        outdoor.sum()
    )

    if total_outdoor == 0:

        raise ValueError(
            "No outdoor cells found."
        )

    def coverage(mask):

        return float(
            100
            * np.sum(mask & outdoor)
            / total_outdoor
        )

    rss_coverage = coverage(rss_ok)

    sinr_coverage = coverage(sinr_ok)

    joint_coverage = coverage(joint_ok)


    # ======================================
    # 10. GEOGRAPHICAL MAP
    # ======================================

    print(
        "Creating geographic coverage map...",
        flush=True
    )

    city_map = folium.Map(
        location=[
            metadata["latitude"],
            metadata["longitude"]
        ],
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
        name="Buildings",
        show=True
    )

    features = []

    records = []

    half = cell_size / 2


    # ======================================
    # 11. GENERATE MAP FEATURES
    # ======================================

    def metric_color(value, threshold):

        if value >= threshold + 20:

            return "#16a34a"

        elif value >= threshold + 10:

            return "#84cc16"

        elif value >= threshold:

            return "#eab308"

        else:

            return "#dc2626"

    for row in range(ny):

        for col in range(nx):

            if not outdoor[row, col]:

                continue

            x, y, z = centers[row, col]

            x = float(x)
            y = float(y)

            lat, lon = local_to_gps(x, y)

            rss = float(rss_dbm[row, col])

            sinr = float(sinr_db[row, col])

            valid = bool(
                valid_signal[row, col]
            )

            covered = bool(
                joint_ok[row, col]
            )

            tower_name = (
                f"Tower {best_tower[row, col] + 1}"
                if valid
                else "None"
            )

            corners = [
                (x-half, y-half),
                (x+half, y-half),
                (x+half, y+half),
                (x-half, y+half),
                (x-half, y-half)
            ]

            gps_polygon = []

            for cx, cy in corners:

                clat, clon = local_to_gps(cx, cy)

                gps_polygon.append(
                    [clon, clat]
                )

            features.append({
                "type": "Feature",

                "geometry": {
                    "type": "Polygon",

                    "coordinates": [
                        gps_polygon
                    ]
                },

                "properties": {
                    "RSS": (
                        f"{rss:.2f} dBm"
                        if valid
                        else "Unavailable"
                    ),

                    "SINR": (
                        f"{sinr:.2f} dB"
                        if valid
                        else "Unavailable"
                    ),

                    "Tower": tower_name,

                    "Status": (
                        "Covered"
                        if covered
                        else "Below threshold"
                        if valid
                        else "No ray sampled"
                    ),

                    "rss_color": (
                        metric_color(
                            rss,
                            rss_threshold
                        )
                        if valid
                        else "#64748b"
                    ),

                    "sinr_color": (
                        metric_color(
                            sinr,
                            sinr_threshold
                        )
                        if valid
                        else "#64748b"
                    ),

                    "joint_color": (
                        "#16a34a"
                        if covered
                        else "#dc2626"
                        if valid
                        else "#64748b"
                    )
                }
            })

            records.append({
                "latitude": lat,

                "longitude": lon,

                "x": x,
                "y": y,

                "rss_dbm": (
                    rss if valid else None
                ),

                "sinr_db": (
                    sinr if valid else None
                ),

                "serving_tower": tower_name,

                "covered": int(covered)
            })

    geojson = {
        "type": "FeatureCollection",
        "features": features
    }


    # ======================================
    # 12. ADD INTERACTIVE LAYERS
    # ======================================

    def add_layer(layer, color_key):

        folium.GeoJson(
            geojson,

            style_function=lambda feature: {
                "fillColor":
                    feature["properties"][color_key],

                "color":
                    feature["properties"][color_key],

                "weight": 0,

                "fillOpacity": 0.65
            },

            tooltip=folium.GeoJsonTooltip(
                fields=[
                    "RSS",
                    "SINR",
                    "Tower",
                    "Status"
                ]
            )

        ).add_to(layer)

        layer.add_to(city_map)

    add_layer(rss_layer, "rss_color")

    add_layer(sinr_layer, "sinr_color")

    add_layer(joint_layer, "joint_color")


    # ======================================
    # 13. ADD BUILDING FOOTPRINTS
    # ======================================

    for building in metadata["buildings"]:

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
            fill_opacity=0.45

        ).add_to(building_layer)

    building_layer.add_to(city_map)


    # ======================================
    # 14. ADD LIVE TOWER LOCATIONS
    # ======================================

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
                f'Height: {tower["z"]} m<br>'
                f'Power: {power} dBm'
            ),

            icon=folium.Icon(
                color="blue",
                icon="signal"
            )

        ).add_to(city_map)

    folium.LayerControl(
        collapsed=False
    ).add_to(city_map)


    # ======================================
    # 15. SAVE SIMULATION OUTPUTS
    # ======================================

    city_map.save(
        str(run_dir / "live_map.html")
    )

    pd.DataFrame(records).to_csv(
        run_dir / "live_coverage.csv",
        index=False
    )

    with open(
        run_dir / "live_coverage.geojson",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(geojson, file)

    results = {
        "rss_coverage": rss_coverage,

        "sinr_coverage": sinr_coverage,

        "joint_coverage": joint_coverage,

        "uncovered_percentage":
            100 - joint_coverage,

        "outdoor_cells": total_outdoor,

        "runtime_seconds":
            time.perf_counter() - start,

        "configuration": config
    }

    with open(
        run_dir / "live_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print(
        "Live simulation completed successfully!",
        flush=True
    )


# ==========================================
# 16. STREAMLIT LIVE SIMULATION PAGE
# ==========================================

def render_live_simulation():

    import streamlit as st

    import plotly.express as px

    st.title("Live 6G Network Simulation")

    st.write(
        "Configure the wireless network and execute "
        "a new Sionna ray-tracing experiment."
    )

    with st.form("live_simulation_form"):

        st.subheader("Radio Configuration")

        col1, col2, col3 = st.columns(3)

        with col1:

            frequency = st.selectbox(
                "Frequency (GHz)",
                [3.5, 6.0, 7.0, 15.0, 28.0]
            )

            bandwidth = st.selectbox(
                "Bandwidth (MHz)",
                [10, 20, 50, 100],
                index=1
            )

        with col2:

            power = st.slider(
                "Power per tower (dBm)",
                min_value=20,
                max_value=46,
                value=40
            )

            array = st.selectbox(
                "TX Antenna Array",
                ["1x1", "2x2", "4x4", "8x8"]
            )

        with col3:

            cell_size = st.selectbox(
                "Measurement Cell Size (m)",
                [5, 10, 20],
                index=1
            )

            samples = st.selectbox(
                "Ray Samples per Tower",
                [100000, 500000, 1000000],
                index=1
            )


        # ==================================
        # 17. TOWER POSITION CONTROLS
        # ==================================

        st.subheader("Tower Configuration")

        tower1, tower2 = st.columns(2)

        with tower1:

            st.markdown("**Tower 1**")

            x1 = st.number_input(
                "Tower 1 X (m)",
                -190.0,
                190.0,
                -70.0
            )

            y1 = st.number_input(
                "Tower 1 Y (m)",
                -190.0,
                190.0,
                -40.0
            )

            z1 = st.slider(
                "Tower 1 Height (m)",
                10,
                100,
                50
            )

        with tower2:

            st.markdown("**Tower 2**")

            x2 = st.number_input(
                "Tower 2 X (m)",
                -190.0,
                190.0,
                70.0
            )

            y2 = st.number_input(
                "Tower 2 Y (m)",
                -190.0,
                190.0,
                40.0
            )

            z2 = st.slider(
                "Tower 2 Height (m)",
                10,
                100,
                50
            )


        # ==================================
        # 18. COVERAGE CRITERIA
        # ==================================

        st.subheader("Coverage Criteria")

        c1, c2, c3 = st.columns(3)

        with c1:

            rss_threshold = st.slider(
                "Minimum RSS (dBm)",
                -120,
                -60,
                -95
            )

        with c2:

            sinr_threshold = st.slider(
                "Minimum SINR (dB)",
                -10,
                30,
                0
            )

        with c3:

            max_depth = st.slider(
                "Maximum Ray Depth",
                1,
                5,
                5
            )

        submitted = st.form_submit_button(
            "Run Live Sionna Simulation",
            type="primary"
        )


    # ======================================
    # 19. LAUNCH SIMULATION PROCESS
    # ======================================

    if submitted:

        if (x1, y1, z1) == (x2, y2, z2):

            st.error(
                "Both towers cannot have "
                "the same position."
            )

        else:

            run_id = (
                time.strftime("%Y%m%d_%H%M%S")
                + "_"
                + uuid.uuid4().hex[:6]
            )

            run_dir = LIVE / run_id

            run_dir.mkdir(exist_ok=False)

            config = {
                "frequency_ghz": frequency,

                "bandwidth_mhz": bandwidth,

                "power_dbm": power,

                "array_size":
                    int(array.split("x")[0]),

                "cell_size": cell_size,

                "samples": samples,

                "max_depth": max_depth,

                "seed": 42,

                "rss_threshold": rss_threshold,

                "sinr_threshold": sinr_threshold,

                "towers": [
                    {
                        "name": "Tower 1",
                        "x": x1,
                        "y": y1,
                        "z": z1
                    },
                    {
                        "name": "Tower 2",
                        "x": x2,
                        "y": y2,
                        "z": z2
                    }
                ]
            }

            with open(
                run_dir / "configuration.json",
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    config,
                    file,
                    indent=4
                )

            st.info(
                "Simulation running. Please wait."
            )

            try:

                with st.spinner(
                    "Executing NVIDIA Sionna..."
                ):

                    process = subprocess.run(
                        [
                            sys.executable,
                            str(Path(__file__).resolve()),
                            str(run_dir)
                        ],

                        cwd=str(BASE),

                        capture_output=True,

                        text=True,

                        errors="replace",

                        timeout=1800
                    )

                log = (
                    process.stdout
                    + "\n"
                    + process.stderr
                )

                (run_dir / "simulation_log.txt").write_text(
                    log,
                    encoding="utf-8"
                )

                if process.returncode == 0:

                    st.success(
                        "Live simulation completed!"
                    )

                else:

                    st.error(
                        "Simulation failed."
                    )

                    st.code(log)

            except subprocess.TimeoutExpired:

                st.error(
                    "Simulation exceeded 30 minutes. "
                    "Reduce the ray sample count "
                    "or antenna array size."
                )


    # ======================================
    # 20. SIMULATION HISTORY
    # ======================================

    completed_runs = sorted(
        LIVE.glob("*/live_summary.json"),
        reverse=True
    )

    if not completed_runs:

        st.info(
            "Run your first live simulation "
            "to generate results."
        )

        return

    st.subheader("Simulation History")

    selected = st.selectbox(
        "Select completed experiment",

        completed_runs,

        format_func=lambda path:
            path.parent.name
    )

    run_dir = selected.parent

    with open(
        selected,
        encoding="utf-8"
    ) as file:

        result = json.load(file)

    config = result["configuration"]

    st.subheader("Live Simulation Results")

    st.caption(
        f'{config["frequency_ghz"]} GHz | '
        f'{config["power_dbm"]} dBm per tower | '
        f'{config["bandwidth_mhz"]} MHz | '
        f'{config["array_size"]}x'
        f'{config["array_size"]} TX array'
    )

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "RSS Coverage",
        f'{result["rss_coverage"]:.2f}%'
    )

    m2.metric(
        "SINR Coverage",
        f'{result["sinr_coverage"]:.2f}%'
    )

    m3.metric(
        "Joint Coverage",
        f'{result["joint_coverage"]:.2f}%'
    )

    m4.metric(
        "Runtime",
        f'{result["runtime_seconds"]:.1f} s'
    )


    # ======================================
    # 21. COVERAGE CHART
    # ======================================

    coverage = pd.DataFrame({
        "Metric": [
            "RSS",
            "SINR",
            "Joint"
        ],

        "Coverage": [
            result["rss_coverage"],
            result["sinr_coverage"],
            result["joint_coverage"]
        ]
    })

    figure = px.bar(
        coverage,

        x="Metric",

        y="Coverage",

        text_auto=".2f",

        color_discrete_sequence=["#76B900"],

        template="plotly_dark"
    )

    figure.update_yaxes(
        range=[0, 100]
    )

    st.plotly_chart(
        figure,
        use_container_width=True
    )


    # ======================================
    # 22. DISPLAY INTERACTIVE MAP
    # ======================================

    st.subheader("Live Geographic Coverage")

    map_url = (
        "http://localhost:8000/"
        f"live_results/{run_dir.name}/live_map.html"
    )

    if hasattr(st, "iframe"):

        st.iframe(
            map_url,
            height=650
        )

    else:

        import streamlit.components.v1 as components

        components.iframe(
            map_url,
            height=650,
            scrolling=True
        )

    st.markdown(
        f"[Open map in browser]({map_url})"
    )

    st.caption(
        "Green = excellent or covered; "
        "yellow = meets threshold; "
        "red = below threshold; "
        "gray = no ray sampled."
    )


    # ======================================
    # 23. DOWNLOAD LIVE RESULTS
    # ======================================

    st.subheader("Export Simulation Results")

    csv_file = run_dir / "live_coverage.csv"

    st.dataframe(
        pd.read_csv(csv_file, nrows=1000),
        use_container_width=True
    )

    st.download_button(
        "Download Coverage CSV",

        data=csv_file.read_bytes(),

        file_name="live_coverage.csv",

        mime="text/csv"
    )

    st.download_button(
        "Download Simulation Summary",

        data=selected.read_bytes(),

        file_name="live_summary.json",

        mime="application/json"
    )


# ==========================================
# 24. WORKER ENTRY POINT
# ==========================================

if __name__ == "__main__":

    run_simulation(
        Path(sys.argv[1])
    )