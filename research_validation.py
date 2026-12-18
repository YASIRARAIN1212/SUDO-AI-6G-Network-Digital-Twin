from pathlib import Path

import json
import sys
import time
import subprocess

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sionna.rt import (
    load_scene,
    PlanarArray,
    Transmitter,
    RadioMapSolver
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE = Path(__file__).resolve().parent

GEO = BASE / "geo_results"

BATCH = time.strftime(
    "%Y%m%d_%H%M%S"
)

OUTPUT = (
    BASE
    / "validation_results"
    / BATCH
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=False
)

FREQUENCY = 3.5e9

POWER = 40

C = 299792458

WAVELENGTH = C / FREQUENCY

start_time = time.perf_counter()

print("=" * 55)

print("6G DIGITAL TWIN RESEARCH VALIDATION")

print("=" * 55)


# ==========================================
# 2. FREE-SPACE VALIDATION SCENE
# ==========================================

print("\nEXPERIMENT 1: FRIIS VALIDATION")

scene = load_scene()

scene.frequency = FREQUENCY

scene.bandwidth = 20e6

scene.temperature = 290.0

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

tower = Transmitter(

    name="validation_tower",

    position=[0.0, 0.0, 25.0],

    power_dbm=POWER
)

scene.add(tower)


# ==========================================
# 3. SIONNA FREE-SPACE RADIO MAP
# ==========================================

solver = RadioMapSolver()

radio_map = solver(

    scene=scene,

    center=[0.0, 0.0, 1.5],

    orientation=[0.0, 0.0, 0.0],

    size=[200, 200],

    cell_size=[10, 10],

    max_depth=1,

    samples_per_tx=2000000,

    seed=42
)

rss = np.asarray(

    radio_map.rss.numpy(),

    dtype=np.float64
)[0]

centers = np.asarray(

    radio_map.cell_centers.numpy(),

    dtype=np.float64
)


# ==========================================
# 4. ANALYTICAL FRIIS MODEL
# ==========================================

tx_position = np.array(
    [0.0, 0.0, 25.0]
)

distance = np.linalg.norm(

    centers - tx_position,

    axis=-1
)

friis_gain = (

    WAVELENGTH
    / (4 * np.pi * distance)

) ** 2

power_watts = 10 ** (

    (POWER - 30) / 10
)

friis_rss_watts = (

    power_watts

    * friis_gain
)

friis_rss_dbm = (

    10 * np.log10(
        friis_rss_watts
    ) + 30
)

simulated_rss_dbm = (

    10 * np.log10(

        np.maximum(
            rss,
            1e-30
        )

    ) + 30
)


# ==========================================
# 5. VALIDATION ERROR METRICS
# ==========================================

eligible_cells = distance >= 35

valid = (

    eligible_cells

    & (rss > 0)

    & np.isfinite(rss)
)

if not np.any(valid):

    raise RuntimeError(
        "No valid free-space cells found."
    )

error = (

    simulated_rss_dbm[valid]

    - friis_rss_dbm[valid]
)

mae = float(
    np.mean(np.abs(error))
)

rmse = float(
    np.sqrt(np.mean(error ** 2))
)

bias = float(
    np.mean(error)
)

max_error = float(
    np.max(np.abs(error))
)

sampled_percentage = float(

    100 * np.sum(valid)

    / np.sum(eligible_cells)
)

print(
    f"Free-Space MAE: {mae:.4f} dB"
)

print(
    f"Free-Space RMSE: {rmse:.4f} dB"
)

print(
    f"Mean Bias: {bias:.4f} dB"
)

print(
    f"Maximum Error: {max_error:.4f} dB"
)

print(
    f"Sampled Cells: "
    f"{sampled_percentage:.2f}%"
)


# ==========================================
# 6. SAVE FRIIS VALIDATION DATA
# ==========================================

friis_data = pd.DataFrame({

    "Distance_m":
        distance[valid],

    "Theoretical_RSS_dBm":
        friis_rss_dbm[valid],

    "Sionna_RSS_dBm":
        simulated_rss_dbm[valid],

    "Error_dB":
        error
})

friis_data.to_csv(

    OUTPUT / "friis_validation.csv",

    index=False
)

friis_metrics = {

    "frequency_ghz": 3.5,

    "power_dbm": POWER,

    "mae_db": mae,

    "rmse_db": rmse,

    "bias_db": bias,

    "maximum_error_db": max_error,

    "sampled_percentage":
        sampled_percentage,

    "valid_cells":
        int(np.sum(valid))
}

with open(

    OUTPUT / "friis_metrics.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        friis_metrics,

        file,

        indent=4
    )


# ==========================================
# 7. PLOT FRIIS COMPARISON
# ==========================================

sorted_data = friis_data.sort_values(
    "Distance_m"
)

plt.figure(figsize=(10, 6))

plt.plot(

    sorted_data["Distance_m"],

    sorted_data["Theoretical_RSS_dBm"],

    label="Analytical Friis Model",

    color="#2563eb",

    linewidth=2
)

plt.scatter(

    sorted_data["Distance_m"],

    sorted_data["Sionna_RSS_dBm"],

    label="Sionna Simulation",

    color="#76B900",

    s=12,

    alpha=0.6
)

plt.xlabel(
    "Distance (m)"
)

plt.ylabel(
    "Received Signal Strength (dBm)"
)

plt.title(
    "Sionna Free-Space Validation vs Friis"
)

plt.legend()

plt.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(

    OUTPUT / "friis_validation.png",

    dpi=200
)

plt.close()


# ==========================================
# 8. LOAD GEOGRAPHICAL DATA
# ==========================================

print(
    "\nEXPERIMENT 2: RAY SAMPLE CONVERGENCE"
)

with open(

    GEO / "geo_metadata.json",

    "r",

    encoding="utf-8"

) as file:

    metadata = json.load(file)

towers = metadata["towers"]

WORKER = BASE / "live_simulation.py"

experiments = [

    (250000, 42),

    (1000000, 42),

    (2000000, 42),

    (2000000, 43)
]

results = []

coverage_maps = {}


# ==========================================
# 9. REPEATED URBAN SIMULATIONS
# ==========================================

for index, (samples, seed) in enumerate(

    experiments,

    start=1
):

    print("\n" + "-" * 45)

    print(
        f"Experiment {index}/{len(experiments)}"
    )

    print(
        f"Samples: {samples}"
    )

    print(
        f"Seed: {seed}"
    )

    run_dir = OUTPUT / (

        f"samples_{samples}_seed_{seed}"
    )

    run_dir.mkdir()

    config = {

        "frequency_ghz": 3.5,

        "bandwidth_mhz": 20,

        "power_dbm": 40,

        "array_size": 1,

        "cell_size": 10,

        "samples": samples,

        "max_depth": 5,

        "seed": seed,

        "rss_threshold": -95,

        "sinr_threshold": 0,

        "towers": towers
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

    process = subprocess.run(

        [

            sys.executable,

            str(WORKER),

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

    (

        run_dir / "simulation_log.txt"

    ).write_text(

        log,

        encoding="utf-8"
    )

    if process.returncode != 0:

        print(log)

        raise RuntimeError(
            "Validation simulation failed."
        )

    with open(

        run_dir / "live_summary.json",

        "r",

        encoding="utf-8"

    ) as file:

        summary = json.load(file)

    coverage = pd.read_csv(

        run_dir / "live_coverage.csv"
    )

    coverage_maps[
        (samples, seed)
    ] = coverage

    result = {

        "Samples": samples,

        "Seed": seed,

        "RSS_Coverage":
            summary["rss_coverage"],

        "SINR_Coverage":
            summary["sinr_coverage"],

        "Joint_Coverage":
            summary["joint_coverage"],

        "Runtime_Seconds":
            summary["runtime_seconds"],

        "Outdoor_Cells":
            summary["outdoor_cells"]
    }

    results.append(result)

    print(

        f"Joint Coverage: "
        f"{result['Joint_Coverage']:.2f}%"
    )

    print(

        f"Runtime: "
        f"{result['Runtime_Seconds']:.2f} seconds"
    )

    pd.DataFrame(results).to_csv(

        OUTPUT / "convergence_results.csv",

        index=False
    )


# ==========================================
# 10. COMPARE MATCHED GEOGRAPHICAL CELLS
# ==========================================

def compare_coverage(first, second):

    merged = first.merge(

        second,

        on=["x", "y"],

        suffixes=("_first", "_second"),

        validate="one_to_one"
    )

    if (

        len(merged) != len(first)

        or len(merged) != len(second)

    ):

        raise RuntimeError(
            "Measurement grids do not match."
        )

    changed = (

        merged["covered_first"]

        != merged["covered_second"]
    )

    both_valid = (

        merged["rss_dbm_first"].notna()

        & merged["rss_dbm_second"].notna()
    )

    rss_difference = np.abs(

        merged.loc[
            both_valid,
            "rss_dbm_first"
        ]

        - merged.loc[
            both_valid,
            "rss_dbm_second"
        ]
    )

    return {

        "matched_cells":
            len(merged),

        "coverage_disagreement_percent":

            float(
                changed.mean() * 100
            ),

        "median_rss_difference_db":

            float(rss_difference.median())

            if len(rss_difference) > 0

            else None
    }


# ==========================================
# 11. CONVERGENCE AND SEED SENSITIVITY
# ==========================================

sample_comparison = compare_coverage(

    coverage_maps[(1000000, 42)],

    coverage_maps[(2000000, 42)]
)

seed_comparison = compare_coverage(

    coverage_maps[(2000000, 42)],

    coverage_maps[(2000000, 43)]
)

validation_table = pd.DataFrame(results)

coverage_1m = float(

    validation_table.loc[

        (validation_table["Samples"] == 1000000)

        & (validation_table["Seed"] == 42),

        "Joint_Coverage"

    ].iloc[0]
)

coverage_2m_seed42 = float(

    validation_table.loc[

        (validation_table["Samples"] == 2000000)

        & (validation_table["Seed"] == 42),

        "Joint_Coverage"

    ].iloc[0]
)

coverage_2m_seed43 = float(

    validation_table.loc[

        (validation_table["Samples"] == 2000000)

        & (validation_table["Seed"] == 43),

        "Joint_Coverage"

    ].iloc[0]
)

convergence_difference = abs(

    coverage_2m_seed42

    - coverage_1m
)

seed_difference = abs(

    coverage_2m_seed43

    - coverage_2m_seed42
)


# ==========================================
# 12. CONVERGENCE CHART
# ==========================================

seed42_results = validation_table[

    validation_table["Seed"] == 42
].sort_values(
    "Samples"
)

plt.figure(figsize=(9, 5))

plt.plot(

    seed42_results["Samples"],

    seed42_results["Joint_Coverage"],

    marker="o",

    color="#76B900",

    linewidth=2
)

plt.xscale("log")

plt.xlabel(
    "Ray Samples per Tower"
)

plt.ylabel(
    "Joint Coverage (%)"
)

plt.title(
    "Ray-Tracing Sample Convergence"
)

plt.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(

    OUTPUT / "validation_convergence.png",

    dpi=200
)

plt.close()


# ==========================================
# 13. COMPUTATIONAL BENCHMARK
# ==========================================

plt.figure(figsize=(9, 5))

plt.bar(

    [

        f"{int(row.Samples):,}\nSeed {row.Seed}"

        for row
        in validation_table.itertuples()
    ],

    validation_table["Runtime_Seconds"],

    color="#2563eb"
)

plt.ylabel(
    "Runtime (Seconds)"
)

plt.title(
    "Computational Performance Benchmark"
)

plt.grid(

    axis="y",

    alpha=0.25
)

plt.tight_layout()

plt.savefig(

    OUTPUT / "validation_runtime.png",

    dpi=200
)

plt.close()


# ==========================================
# 14. RANDOM SEED COMPARISON
# ==========================================

plt.figure(figsize=(7, 5))

plt.bar(

    ["Seed 42", "Seed 43"],

    [

        coverage_2m_seed42,

        coverage_2m_seed43
    ],

    color=[
        "#76B900",
        "#2563eb"
    ]
)

plt.ylim(
    0,
    105
)

plt.ylabel(
    "Joint Coverage (%)"
)

plt.title(
    "Random Seed Sensitivity at 2M Samples"
)

plt.tight_layout()

plt.savefig(

    OUTPUT / "validation_seed_comparison.png",

    dpi=200
)

plt.close()


# ==========================================
# 15. FINAL VALIDATION SUMMARY
# ==========================================

elapsed = (

    time.perf_counter()

    - start_time
)

validation_summary = {

    "friis_validation":
        friis_metrics,

    "convergence_difference_pp":
        convergence_difference,

    "random_seed_difference_pp":
        seed_difference,

    "convergence_cell_comparison":
        sample_comparison,

    "random_seed_cell_comparison":
        seed_comparison,

    "total_runtime_seconds":
        elapsed,

    "urban_validation_experiments":
        len(experiments)
}

with open(

    OUTPUT / "research_validation_summary.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        validation_summary,

        file,

        indent=4
    )

print("\n" + "=" * 55)

print("FINAL RESEARCH VALIDATION RESULTS")

print("=" * 55)

print(
    f"Free-Space MAE: {mae:.4f} dB"
)

print(
    f"Free-Space RMSE: {rmse:.4f} dB"
)

print(
    f"Free-Space Sampled Cells: "
    f"{sampled_percentage:.2f}%"
)

print(
    f"Coverage Convergence Difference: "
    f"{convergence_difference:.4f} pp"
)

print(
    f"Random Seed Difference: "
    f"{seed_difference:.4f} pp"
)

print(

    "Convergence Cell Disagreement: "

    f"{sample_comparison['coverage_disagreement_percent']:.2f}%"
)

print(

    "Seed Cell Disagreement: "

    f"{seed_comparison['coverage_disagreement_percent']:.2f}%"
)

print(
    f"Total Runtime: {elapsed:.2f} seconds"
)

print("\nCOMPLETE BENCHMARK TABLE")

print(
    validation_table.round(4).to_string(
        index=False
    )
)

print("\nResults saved to:")

print(OUTPUT)

print("\nResearch validation completed!")