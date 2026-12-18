from pathlib import Path
from urllib.parse import quote

import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


# ==========================================
# 1. DASHBOARD CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="6G Digital Twin Research Platform",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE = Path(__file__).resolve().parent

GEO = BASE / "geo_results"

GREEN = "#76B900"

MAP_SERVER = "http://localhost:8000"


# ==========================================
# 2. DASHBOARD CSS DESIGN
# ==========================================

st.markdown(
    """
    <style>

    .stApp {
        background-color: #0c1117;
        color: #ffffff;
    }

    [data-testid="stSidebar"] {
        background-color: #121a20;
    }

    [data-testid="stMetric"] {
        background-color: #182129;
        padding: 18px;
        border-radius: 12px;
        border-left: 4px solid #76B900;
    }

    [data-testid="stMetricValue"] {
        color: #91d633;
    }

    h1, h2, h3 {
        color: #eaf0e8;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================
# 3. JSON LOADING FUNCTION
# ==========================================

def load_json(path):

    try:

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    except (OSError, ValueError):

        return {}


# ==========================================
# 4. CSV LOADING FUNCTION
# ==========================================

@st.cache_data(show_spinner=False)
def read_csv_file(path, modified_time):

    return pd.read_csv(
        path,
        nrows=1000
    )


def load_csv(path):

    try:

        return read_csv_file(
            str(path),
            path.stat().st_mtime
        )

    except Exception as error:

        st.warning(
            f"Cannot read {path.name}: {error}"
        )

        return pd.DataFrame()


# ==========================================
# 5. AUTOMATIC FILE DISCOVERY
# ==========================================

def find_files(extensions, keywords=None):

    files = []

    for path in BASE.rglob("*"):

        if not path.is_file():

            continue

        if path.suffix.lower() not in extensions:

            continue

        relative = str(
            path.relative_to(BASE)
        ).lower()

        if keywords:

            if not any(
                word.lower() in relative
                for word in keywords
            ):

                continue

        files.append(path)

    return sorted(files)


def relative_name(path):

    return str(
        path.relative_to(BASE)
    )


# ==========================================
# 6. LOAD SIMULATION RESULTS
# ==========================================

geo_summary = load_json(
    GEO / "geographic_summary.json"
)

optimization = load_json(
    GEO / "geo_optimization_summary.json"
)

geo_metadata = load_json(
    GEO / "geo_metadata.json"
)


def percent(value):

    if value is None:

        return "N/A"

    return f"{float(value):.2f}%"


# ==========================================
# 7. PLOTLY CHART STYLING
# ==========================================

def style_chart(figure):

    figure.update_layout(

        template="plotly_dark",

        paper_bgcolor="#101820",

        plot_bgcolor="#101820",

        font_color="#ffffff",

        margin=dict(
            l=30,
            r=30,
            t=45,
            b=30
        ),

        legend_title_text=""
    )

    return figure


# ==========================================
# 8. IMAGE GALLERY FUNCTION
# ==========================================

def image_gallery(keywords, widget_key):

    images = find_files(
        {
            ".png",
            ".jpg",
            ".jpeg",
            ".webp"
        },
        keywords
    )

    if not images:

        st.info(
            "No matching simulation images found."
        )

        return

    selected = st.selectbox(

        "Select visualization",

        images,

        format_func=relative_name,

        key=widget_key
    )

    st.image(

        str(selected),

        caption=selected.name,

        use_container_width=True
    )


# ==========================================
# 9. RESEARCH DATA VIEWER
# ==========================================

def data_viewer(keywords, widget_key):

    files = find_files(
        {".csv"},
        keywords
    )

    if not files:

        st.info(
            "No matching CSV result files found."
        )

        return

    selected = st.selectbox(

        "Select result file",

        files,

        format_func=relative_name,

        key=f"{widget_key}_file"
    )

    data = load_csv(selected)

    if data.empty:

        return

    st.dataframe(
        data,
        use_container_width=True
    )

    st.caption(
        "Table preview: first 1,000 records."
    )

    numeric_columns = list(
        data.select_dtypes(
            include=np.number
        ).columns
    )

    if numeric_columns:

        st.subheader(
            "Interactive Results Chart"
        )

        c1, c2 = st.columns(2)

        with c1:

            x_column = st.selectbox(
                "X-axis",
                list(data.columns),
                key=f"{widget_key}_x"
            )

        with c2:

            y_column = st.selectbox(
                "Y-axis",
                numeric_columns,
                key=f"{widget_key}_y"
            )

        chart_type = st.radio(

            "Chart type",

            ["Bar", "Line", "Scatter"],

            horizontal=True,

            key=f"{widget_key}_chart"
        )

        chart_data = data.head(100)

        if chart_type == "Bar":

            figure = px.bar(

                chart_data,

                x=x_column,

                y=y_column,

                color_discrete_sequence=[GREEN]
            )

        elif chart_type == "Line":

            figure = px.line(

                chart_data,

                x=x_column,

                y=y_column,

                markers=True,

                color_discrete_sequence=[GREEN]
            )

        else:

            figure = px.scatter(

                chart_data,

                x=x_column,

                y=y_column,

                color_discrete_sequence=[GREEN]
            )

        st.plotly_chart(

            style_chart(figure),

            use_container_width=True
        )

        st.caption(
            "Chart displays the first 100 records."
        )

    if selected.stat().st_size <= 50 * 1024**2:

        st.download_button(

            label="Download Complete CSV",

            data=selected.read_bytes(),

            file_name=selected.name,

            mime="text/csv",

            key=f"{widget_key}_download"
        )

    else:

        st.info(
            f"Large dataset saved at: {selected}"
        )


# ==========================================
# 10. GEOGRAPHICAL MAP FUNCTION
# ==========================================

def display_map(filename):

    path = GEO / filename

    if not path.exists():

        st.warning(
            f"Map not found: {filename}"
        )

        return

    url = f"{MAP_SERVER}/{quote(filename)}"

    if hasattr(st, "iframe"):

        st.iframe(
            url,
            height=650
        )

    else:

        import streamlit.components.v1 as components

        components.iframe(

            url,

            height=650,

            scrolling=True
        )

    st.markdown(
        f"[Open Map in Separate Browser Tab]({url})"
    )

    st.caption(
        "The geographic map server must be "
        "running on port 8000."
    )


# ==========================================
# 11. SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.title("📡 6G DIGITAL TWIN")

    st.caption(
        "AI-Driven Wireless Research Platform"
    )

    st.markdown("---")

    page = st.radio(

        "Research Modules",

        [
            "Overview",
            "Live Simulation",
            "3D City Simulation",
            "Geographic Digital Twin",
            "Network Optimization",
            "Artificial Intelligence",
            "Beamforming",
            "MIMO Analysis",
            "Capacity Analysis",
            "Research Data",
            "Project Architecture"
        ]
    )

    st.markdown("---")

    st.subheader("Technology Stack")

    st.write("NVIDIA Sionna RT")

    st.write("PyTorch")

    st.write("OpenStreetMap")

    st.write("Streamlit")

    st.write("Plotly")

    st.write("Python")

    if st.button("Refresh Results"):

        st.cache_data.clear()

    st.markdown("---")

    st.caption(
        "Independent 6G Research Prototype"
    )


# ==========================================
# 12. OVERVIEW PAGE
# ==========================================

if page == "Overview":

    st.title(
        "AI-Driven 6G Network Digital Twin"
    )

    st.write(
        "Wireless network simulation, intelligent "
        "optimization, geographic digital twins, "
        "beamforming and MIMO research."
    )

    st.subheader(
        "Geographic Network Performance"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(

        "RSS Coverage",

        percent(
            geo_summary.get("rss_coverage")
        )
    )

    c2.metric(

        "SINR Coverage",

        percent(
            geo_summary.get("sinr_coverage")
        )
    )

    c3.metric(

        "Optimized Coverage",

        percent(
            optimization.get(
                "optimized_coverage"
            )
        )
    )

    improvement = optimization.get(
        "improvement_pp"
    )

    c4.metric(

        "Coverage Improvement",

        (
            f"{improvement:.2f} pp"

            if improvement is not None

            else "N/A"
        )
    )

    st.subheader(
        "Previously Recorded Research Results"
    )

    st.caption(
        "Historical results from earlier "
        "completed simulation experiments."
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Previous Joint Coverage",
        "96.02%"
    )

    b.metric(
        "Advanced AI Accuracy",
        "83.96%"
    )

    c.metric(
        "Theoretical MIMO Capacity",
        "633.25 Mbps"
    )

    d.metric(
        "Training Records",
        "460,800"
    )

    st.subheader(
        "Optimized Geographic Network"
    )

    display_map(
        "geo_optimized_map.html"
    )

    st.subheader(
        "Research Workflow"
    )

    workflow = pd.DataFrame({

        "Research Stage": [

            "Wireless Signal Simulation",

            "3D City Ray Tracing",

            "Multi-Tower Optimization",

            "AI Dataset Generation",

            "Deep Learning Prediction",

            "AI Network Optimization",

            "Beamforming",

            "Adaptive Beamforming",

            "MIMO Analysis",

            "Capacity Analysis",

            "Geographic Digital Twin",

            "Geographic Coverage",

            "Geographic Optimization",

            "Integrated Dashboard",

            "Live Simulation Controls"
        ],

        "Status": [

            "Completed",

            "Completed",

            "Completed",

            "Completed",

            "Completed",

            "Completed",

            "Completed",

            "Completed",

            "Completed",

            "Completed",

            "Completed",

            "Completed",

            "Completed",

            "Completed",

            "Integrated"
        ]
    })

    st.dataframe(

        workflow,

        use_container_width=True,

        hide_index=True
    )


# ==========================================
# 13. LIVE SIMULATION PAGE
# ==========================================

elif page == "Live Simulation":

    try:

        from live_simulation import (
            render_live_simulation
        )

    except ImportError as error:

        st.error(
            "Cannot load live_simulation.py. "
            "Make sure the file exists inside "
            "your 6G Project folder."
        )

        st.code(str(error))

    else:

        render_live_simulation()


# ==========================================
# 14. 3D CITY SIMULATION PAGE
# ==========================================

elif page == "3D City Simulation":

    st.title(
        "3D City Ray Tracing"
    )

    st.write(
        "Explore the 3D city environment, "
        "wireless propagation, buildings "
        "and signal coverage."
    )

    image_gallery(

        [
            "city",
            "scene",
            "coverage",
            "network",
            "simulation"
        ],

        "city_images"
    )

    st.subheader(
        "Simulation Results"
    )

    data_viewer(

        [
            "simulation",
            "coverage"
        ],

        "city_data"
    )


# ==========================================
# 15. GEOGRAPHIC DIGITAL TWIN PAGE
# ==========================================

elif page == "Geographic Digital Twin":

    st.title(
        "Real Geographic Digital Twin"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(

        "Modelled Buildings",

        geo_metadata.get(
            "building_count",
            "N/A"
        )
    )

    c2.metric(

        "Outdoor Measurement Cells",

        geo_summary.get(
            "total_outdoor_cells",
            "N/A"
        )
    )

    c3.metric(

        "Joint Coverage",

        percent(
            geo_summary.get(
                "joint_coverage"
            )
        )
    )

    option = st.radio(

        "Select Geographic Map",

        [
            "Real City Map",

            "RSS and SINR Coverage",

            "Optimized Network"
        ],

        horizontal=True
    )

    maps = {

        "Real City Map":
            "real_city_map.html",

        "RSS and SINR Coverage":
            "geographic_coverage.html",

        "Optimized Network":
            "geo_optimized_map.html"
    }

    display_map(
        maps[option]
    )

    st.subheader(
        "Geographic Coverage Statistics"
    )

    if geo_summary:

        coverage = pd.DataFrame({

            "Metric": [
                "RSS",
                "SINR",
                "Joint Coverage"
            ],

            "Coverage": [

                geo_summary.get(
                    "rss_coverage", 0
                ),

                geo_summary.get(
                    "sinr_coverage", 0
                ),

                geo_summary.get(
                    "joint_coverage", 0
                )
            ]
        })

        figure = px.bar(

            coverage,

            x="Metric",

            y="Coverage",

            text_auto=".2f",

            color_discrete_sequence=[GREEN]
        )

        figure.update_yaxes(

            range=[0, 100],

            title="Coverage (%)"
        )

        st.plotly_chart(

            style_chart(figure),

            use_container_width=True
        )

    data_viewer(

        ["geographic_coverage"],

        "geo_data"
    )


# ==========================================
# 16. NETWORK OPTIMIZATION PAGE
# ==========================================

elif page == "Network Optimization":

    st.title(
        "Intelligent Network Optimization"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(

        "Baseline Coverage",

        percent(
            optimization.get(
                "baseline_coverage"
            )
        )
    )

    c2.metric(

        "Optimized Coverage",

        percent(
            optimization.get(
                "optimized_coverage"
            )
        )
    )

    improvement = optimization.get(
        "improvement_pp"
    )

    c3.metric(

        "Coverage Improvement",

        (
            f"{improvement:.2f} pp"

            if improvement is not None

            else "N/A"
        )
    )

    st.subheader(
        "Best Tower Configuration"
    )

    if optimization:

        st.json({

            "Tower 1":
                optimization.get(
                    "tower_1_position"
                ),

            "Tower 2":
                optimization.get(
                    "tower_2_position"
                ),

            "Configurations Tested":
                optimization.get(
                    "configurations_tested"
                ),

            "Runtime":
                optimization.get(
                    "runtime_seconds"
                )
        })

        baseline = optimization.get(
            "baseline_coverage"
        )

        optimized = optimization.get(
            "optimized_coverage"
        )

        if baseline is not None and optimized is not None:

            figure = go.Figure(

                go.Bar(

                    x=[
                        "Baseline",
                        "Optimized"
                    ],

                    y=[
                        baseline,
                        optimized
                    ],

                    marker_color=[
                        "#64748b",
                        GREEN
                    ],

                    text=[
                        f"{baseline:.2f}%",
                        f"{optimized:.2f}%"
                    ],

                    textposition="auto"
                )
            )

            figure.update_yaxes(

                range=[0, 100],

                title="Joint Coverage (%)"
            )

            st.plotly_chart(

                style_chart(figure),

                use_container_width=True
            )

    display_map(
        "geo_optimized_map.html"
    )

    st.subheader(
        "Network Optimization Rankings"
    )

    data_viewer(

        [
            "ranking",
            "optimizer",
            "optimization"
        ],

        "optimization_data"
    )


# ==========================================
# 17. ARTIFICIAL INTELLIGENCE PAGE
# ==========================================

elif page == "Artificial Intelligence":

    st.title(
        "AI-Based Wireless Network Prediction"
    )

    st.caption(
        "Recorded results from the earlier "
        "advanced multi-tower AI experiment."
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Coverage Accuracy",
        "83.96%"
    )

    b.metric(
        "Balanced Accuracy",
        "81.59%"
    )

    c.metric(
        "RSS MAE",
        "5.01 dB"
    )

    d.metric(
        "SINR MAE",
        "10.59 dB"
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Training Records",
        "460,800"
    )

    c2.metric(
        "Simulation Scenarios",
        "72"
    )

    st.subheader(
        "AI Training and Validation"
    )

    image_gallery(

        [
            "training",
            "loss",
            "ai",
            "model"
        ],

        "ai_images"
    )

    st.subheader(
        "Saved AI Models"
    )

    models = find_files({

        ".pth",

        ".pt",

        ".keras",

        ".h5",

        ".onnx"
    })

    if models:

        model_table = pd.DataFrame([

            {

                "Model":
                    relative_name(model),

                "Size MB":
                    round(
                        model.stat().st_size / 1024**2,
                        2
                    )
            }

            for model in models
        ])

        st.dataframe(

            model_table,

            use_container_width=True
        )

    else:

        st.info(
            "No saved model files found."
        )

    st.subheader(
        "AI Training and Prediction Datasets"
    )

    data_viewer(

        [
            "dataset",
            "training",
            "prediction",
            "ai"
        ],

        "ai_data"
    )

    st.info(
        "Earlier trained AI models require validation "
        "or retraining before being used on the "
        "new geographic city scene."
    )


# ==========================================
# 18. BEAMFORMING PAGE
# ==========================================

elif page == "Beamforming":

    st.title(
        "Beamforming and Adaptive Beamforming"
    )

    st.caption(
        "Historical antenna and beam experiments."
    )

    beamforming = pd.DataFrame({

        "Array": [

            "1x1",

            "2x2",

            "4x4",

            "8x8"
        ],

        "Joint Coverage": [

            96.1875,

            90.9375,

            90.515625,

            83.65625
        ]
    })

    figure = px.bar(

        beamforming,

        x="Array",

        y="Joint Coverage",

        text_auto=".2f",

        color_discrete_sequence=[GREEN]
    )

    figure.update_yaxes(

        range=[0, 100],

        title="Coverage (%)"
    )

    st.plotly_chart(

        style_chart(figure),

        use_container_width=True
    )

    st.subheader(
        "Adaptive Beamforming Results"
    )

    adaptive = pd.DataFrame({

        "Mode": [

            "Baseline",

            "Best Fixed Beam",

            "Adaptive Beam"
        ],

        "Coverage": [

            96.09,

            92.08,

            94.27
        ]
    })

    figure = px.bar(

        adaptive,

        x="Mode",

        y="Coverage",

        color="Mode",

        text_auto=".2f"
    )

    figure.update_yaxes(

        range=[0, 100],

        title="Coverage (%)"
    )

    st.plotly_chart(

        style_chart(figure),

        use_container_width=True
    )

    st.write(
        "Adaptive beam selection improved the "
        "tested fixed beam result, but did not "
        "exceed the isotropic baseline coverage."
    )

    image_gallery(

        [
            "beamforming",
            "adaptive_beam"
        ],

        "beam_images"
    )

    data_viewer(

        [
            "beamforming",
            "adaptive_beam"
        ],

        "beam_data"
    )


# ==========================================
# 19. MIMO ANALYSIS PAGE
# ==========================================

elif page == "MIMO Analysis":

    st.title(
        "Multiple Input Multiple Output"
    )

    st.caption(
        "Recorded MIMO channel analysis results."
    )

    mimo = pd.DataFrame({

        "Configuration": [

            "1x1",

            "2x2",

            "4x4"
        ],

        "TX Antennas": [
            1, 2, 4
        ],

        "RX Antennas": [
            1, 2, 4
        ],

        "Effective Rank": [

            1.0,

            1.0,

            1.085938
        ]
    })

    st.dataframe(

        mimo,

        use_container_width=True
    )

    figure = px.bar(

        mimo,

        x="Configuration",

        y="Effective Rank",

        text_auto=".3f",

        color_discrete_sequence=[GREEN]
    )

    st.plotly_chart(

        style_chart(figure),

        use_container_width=True
    )

    st.write(
        "The evaluated MIMO channels exhibited "
        "limited spatial multiplexing richness "
        "in the tested environment."
    )

    image_gallery(

        [
            "mimo",
            "rank",
            "singular"
        ],

        "mimo_images"
    )

    data_viewer(

        [
            "mimo",
            "rank",
            "channel"
        ],

        "mimo_data"
    )


# ==========================================
# 20. CAPACITY ANALYSIS PAGE
# ==========================================

elif page == "Capacity Analysis":

    st.title(
        "Network Capacity and Spectral Efficiency"
    )

    st.caption(
        "Recorded theoretical capacities "
        "at 40 dBm transmission power."
    )

    capacity = pd.DataFrame({

        "Configuration": [

            "1x1",

            "2x2",

            "4x4"
        ],

        "Spectral Efficiency": [

            17.346523,

            25.643272,

            31.662411
        ],

        "Equal Power Capacity": [

            346.930450,

            512.865417,

            633.248169
        ],

        "Beamforming Capacity": [

            346.930450,

            388.645416,

            428.890503
        ]
    })

    a, b, c = st.columns(3)

    a.metric(

        "Maximum Capacity",

        "633.25 Mbps"
    )

    b.metric(

        "Capacity Improvement",

        "82.52%"
    )

    c.metric(

        "Spectral Efficiency",

        "31.66 bps/Hz"
    )

    st.dataframe(

        capacity,

        use_container_width=True
    )

    figure = go.Figure()

    figure.add_trace(

        go.Bar(

            name="Equal Power",

            x=capacity["Configuration"],

            y=capacity[
                "Equal Power Capacity"
            ],

            marker_color=GREEN
        )
    )

    figure.add_trace(

        go.Bar(

            name="Beamforming",

            x=capacity["Configuration"],

            y=capacity[
                "Beamforming Capacity"
            ],

            marker_color="#38bdf8"
        )
    )

    figure.update_layout(

        barmode="group",

        yaxis_title="Capacity (Mbps)"
    )

    st.plotly_chart(

        style_chart(figure),

        use_container_width=True
    )

    st.subheader(
        "Spectral Efficiency Comparison"
    )

    figure2 = px.line(

        capacity,

        x="Configuration",

        y="Spectral Efficiency",

        markers=True,

        color_discrete_sequence=[GREEN]
    )

    figure2.update_yaxes(

        title="Spectral Efficiency (bps/Hz)"
    )

    st.plotly_chart(

        style_chart(figure2),

        use_container_width=True
    )

    st.warning(
        "These are theoretical simulated capacities, "
        "not actual measured internet speeds."
    )

    data_viewer(

        [
            "capacity",
            "spectral"
        ],

        "capacity_data"
    )


# ==========================================
# 21. RESEARCH DATA PAGE
# ==========================================

elif page == "Research Data":

    st.title(
        "Research Data Repository"
    )

    files = find_files({

        ".csv",

        ".json",

        ".png",

        ".jpg",

        ".html",

        ".npz",

        ".pth",

        ".pt",

        ".xml",

        ".ply",

        ".geojson",

        ".osm"
    })

    records = []

    for file in files:

        records.append({

            "File":
                relative_name(file),

            "Type":
                file.suffix,

            "Size MB":
                round(
                    file.stat().st_size / 1024**2,
                    3
                )
        })

    st.metric(

        "Research Files Detected",

        len(records)
    )

    if records:

        st.dataframe(

            pd.DataFrame(records),

            use_container_width=True
        )

    st.subheader(
        "Explore Research Datasets"
    )

    data_viewer(

        None,

        "all_research"
    )

    st.subheader(
        "Export Geographic Results"
    )

    output_files = [

        "geographic_summary.json",

        "geo_optimization_summary.json",

        "geo_optimization_ranking.csv",

        "geo_verified_ranking.csv"
    ]

    for name in output_files:

        path = GEO / name

        if path.exists():

            st.download_button(

                label=f"Download {name}",

                data=path.read_bytes(),

                file_name=name,

                key=f"export_{name}"
            )


# ==========================================
# 22. PROJECT ARCHITECTURE PAGE
# ==========================================

elif page == "Project Architecture":

    st.title(
        "Complete 6G System Architecture"
    )

    st.graphviz_chart("""
    digraph G {

        graph [
            bgcolor="#101820",
            rankdir=TB
        ]

        node [
            shape=box,
            style="rounded,filled",
            fillcolor="#234128",
            fontcolor="white",
            color="#76B900"
        ]

        edge [
            color="#76B900"
        ]

        A [label="OpenStreetMap Data"]

        B [label="3D Geographic Digital Twin"]

        C [label="NVIDIA Sionna RT"]

        D [label="RSS and SINR Coverage"]

        E [label="Research Dataset"]

        F [label="PyTorch Artificial Intelligence"]

        G [label="Network Optimization"]

        H [label="Beamforming and MIMO"]

        I [label="Capacity Analysis"]

        J [label="Integrated Dashboard"]

        K [label="Live Simulation Controls"]

        L [label="New Simulation Results"]

        A -> B

        B -> C

        C -> D

        C -> H

        D -> E

        E -> F

        D -> G

        H -> I

        F -> J

        G -> J

        I -> J

        J -> K

        K -> C

        C -> L

        L -> J

    }
    """)

    st.subheader(
        "Technology Stack"
    )

    technologies = pd.DataFrame({

        "Component": [

            "Wireless Simulation",

            "Deep Learning",

            "Data Processing",

            "Geographic Data",

            "Coordinate Transformation",

            "Interactive Maps",

            "Data Visualization",

            "Dashboard",

            "Live Simulation Execution"
        ],

        "Technology": [

            "NVIDIA Sionna RT",

            "PyTorch",

            "NumPy and Pandas",

            "OpenStreetMap",

            "PyProj",

            "Folium",

            "Plotly",

            "Streamlit",

            "Python Subprocess"
        ]
    })

    st.table(technologies)

    st.subheader(
        "Research Limitations"
    )

    st.markdown("""
    - Building heights and materials are simplified.

    - Wireless results are simulation estimates.

    - Earlier AI models require validation on new scenes.

    - Tower sites are experimental locations.

    - 3.5 GHz represents a baseline experimental frequency.

    - Higher-frequency simulations are exploratory.

    - Capacity results represent idealized conditions.

    - Live antenna configurations do not automatically
      implement optimized adaptive beamforming.
    """)


# ==========================================
# 23. DASHBOARD FOOTER
# ==========================================

st.markdown("---")

st.caption(
    "AI-Driven 6G Network Digital Twin | "
    "Powered by NVIDIA Sionna RT | "
    "Independent Research Prototype"
)