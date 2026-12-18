
import streamlit as st
import pandas as pd
import subprocess
import sys
import os
import json

from pathlib import Path


def render_ai_panel():

    base = Path(__file__).resolve().parent
    output = base / "optimization"

    st.header("AI Network Optimization")

    st.caption(
        "PyTorch prediction with NVIDIA Sionna validation"
    )

    st.info(
        "Current optimization: one tower, "
        "3.5 GHz, 40 dBm, six candidate configurations."
    )

    model_path = base / "models" / "6g_ai_model.pth"

    if not model_path.exists():

        st.error(
            "Trained AI model not found. "
            "Run train_ai.py first."
        )

        return

    # =====================================
    # RUN THE AI OPTIMIZER
    # =====================================

    if st.button(
        "Recommend Best Tower Location",
        type="primary"
    ):

        with st.spinner(
            "AI is evaluating network configurations..."
        ):

            env = os.environ.copy()
            env["MPLBACKEND"] = "Agg"

            process = subprocess.run(
                [
                    sys.executable,
                    str(base / "optimize_network.py")
                ],
                cwd=str(base),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace"
            )

        if process.returncode != 0:

            st.error("Optimization failed.")

            st.code(process.stderr)

            return

        st.success("AI optimization completed!")

        with st.expander("Simulation log"):
            st.code(process.stdout)

    # =====================================
    # LOAD OPTIMIZATION RESULTS
    # =====================================

    report = output / "optimization_summary.json"

    if not report.exists():

        st.info(
            "Click Recommend Best Tower Location "
            "to generate your first results."
        )

        return

    with open(report) as file:
        result = json.load(file)

    # =====================================
    # PERFORMANCE METRICS
    # =====================================

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Baseline Coverage",
        f"{result['baseline_coverage']:.2f}%"
    )

    c2.metric(
        "AI Selected Coverage",
        f"{result['optimized_coverage']:.2f}%"
    )

    c3.metric(
        "Coverage Difference",
        f"{result['improvement']:.2f} pp"
    )

    st.subheader("Recommended Tower Location")

    x, y, z = result["recommended_position"]

    c1, c2, c3 = st.columns(3)

    c1.metric("X Coordinate", f"{x:.1f} m")
    c2.metric("Y Coordinate", f"{y:.1f} m")
    c3.metric("Tower Height", f"{z:.1f} m")

    # =====================================
    # COVERAGE COMPARISON
    # =====================================

    st.subheader("Network Coverage Comparison")

    left, right = st.columns(2)

    with left:

        st.markdown("**Original Network**")

        image = output / "baseline_coverage.png"

        if image.exists():
            st.image(str(image))

    with right:

        st.markdown("**AI Recommended Network**")

        image = output / "optimized_coverage.png"

        if image.exists():
            st.image(str(image))

    # =====================================
    # CANDIDATE RANKING
    # =====================================

    st.subheader("AI Candidate Ranking")

    ranking_path = output / "candidate_ranking.csv"

    if ranking_path.exists():

        ranking = pd.read_csv(ranking_path)

        st.dataframe(
            ranking,
            hide_index=True
        )

        st.bar_chart(
            ranking["predicted_coverage"]
        )

        st.download_button(
            "Download Candidate Ranking",
            data=ranking_path.read_bytes(),
            file_name="candidate_ranking.csv",
            mime="text/csv"
        )

    # =====================================
    # OPTIMIZATION GRAPH
    # =====================================

    comparison = (
        output / "optimization_comparison.png"
    )

    if comparison.exists():
        st.image(str(comparison))

    st.download_button(
        "Download Optimization Report",
        data=report.read_bytes(),
        file_name="optimization_summary.json",
        mime="application/json"
    )

    st.caption(
        "Coverage results represent simulated grid cells, "
        "not measured field performance."
    )
