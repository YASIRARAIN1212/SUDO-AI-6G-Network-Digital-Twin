from pathlib import Path

import json
import sys
import time
import subprocess

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE = Path(__file__).resolve().parent

GEO = BASE / "geo_results"

WORKER = BASE / "live_simulation.py"

BATCH_ID = time.strftime(
    "%Y%m%d_%H%M%S"
)

OUTPUT = (
    GEO
    / "frequency_results"
    / BATCH_ID
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=False
)

FREQUENCIES = [
    3.5,
    7.0,
    15.0,
    28.0
]

SEEDS = [42, 43]

POWER = 40

BANDWIDTH = 20

CELL_SIZE = 10

SAMPLES = 500000

RSS_THRESHOLD = -95

SINR_THRESHOLD = 0

start_time = time.perf_counter()


# ==========================================
# 2. CHECK REQUIRED FILES
# ==========================================

required_files = [

    WORKER,

    GEO / "real_city.xml",

    GEO / "geo_metadata.json"
]

for file in required_files:

    if not file.exists():

        raise FileNotFoundError(
            f"Required file not found: {file}"
        )


# ==========================================
# 3. LOAD EXISTING TOWER POSITIONS
# ==========================================

with open(
    GEO / "geo_metadata.json",
    "r",
    encoding="utf-8"
) as file:

    metadata = json.load(file)

towers = metadata["towers"]

print("=" * 50)

print("ADVANCED FREQUENCY ANALYSIS")

print("=" * 50)

print("Frequencies:", FREQUENCIES)

print("Random seeds:", SEEDS)

print(
    "Total experiments:",
    len(FREQUENCIES) * len(SEEDS)
)

print(
    "Tower locations are fixed "
    "across all experiments."
)


# ==========================================
# 4. RUN FREQUENCY EXPERIMENTS
# ==========================================

results = []

experiment = 0

total_experiments = (
    len(FREQUENCIES) * len(SEEDS)
)

for frequency in FREQUENCIES:

    for seed in SEEDS:

        experiment += 1

        frequency_name = str(
            frequency
        ).replace(".", "_")

        run_dir = (
            OUTPUT
            / f"{frequency_name}GHz_seed_{seed}"
        )

        run_dir.mkdir()

        print("\n" + "-" * 50)

        print(
            f"Experiment "
            f"{experiment}/{total_experiments}"
        )

        print(
            f"Frequency: {frequency} GHz"
        )

        print(
            f"Random seed: {seed}"
        )


        # ==================================
        # 5. SIMULATION CONFIGURATION
        # ==================================

        config = {

            "frequency_ghz": frequency,

            "bandwidth_mhz": BANDWIDTH,

            "power_dbm": POWER,

            "array_size": 1,

            "cell_size": CELL_SIZE,

            "samples": SAMPLES,

            "max_depth": 5,

            "seed": seed,

            "rss_threshold": RSS_THRESHOLD,

            "sinr_threshold": SINR_THRESHOLD,

            "towers": towers
        }

        config_file = (
            run_dir
            / "configuration.json"
        )

        with open(
            config_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                config,
                file,
                indent=4
            )


        # ==================================
        # 6. EXECUTE SIONNA SIMULATION
        # ==================================

        try:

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

        except subprocess.TimeoutExpired:

            raise RuntimeError(

                f"Simulation timed out "
                f"at {frequency} GHz."
            )

        log = (
            process.stdout
            + "\n"
            + process.stderr
        )

        with open(

            run_dir / "simulation_log.txt",

            "w",

            encoding="utf-8"

        ) as file:

            file.write(log)

        if process.returncode != 0:

            print(log)

            raise RuntimeError(

                f"Simulation failed "
                f"at {frequency} GHz."
            )


        # ==================================
        # 7. LOAD SIMULATION SUMMARY
        # ==================================

        with open(

            run_dir / "live_summary.json",

            "r",

            encoding="utf-8"

        ) as file:

            summary = json.load(file)

        coverage_data = pd.read_csv(

            run_dir / "live_coverage.csv"
        )

        rss_values = pd.to_numeric(

            coverage_data["rss_dbm"],

            errors="coerce"
        ).dropna()

        sinr_values = pd.to_numeric(

            coverage_data["sinr_db"],

            errors="coerce"
        ).dropna()


        # ==================================
        # 8. CALCULATE PERFORMANCE METRICS
        # ==================================

        wavelength = (
            299792458
            / (frequency * 1e9)
            * 1000
        )

        extra_path_loss = (

            20 * np.log10(
                frequency / 3.5
            )
        )

        valid_signal_percentage = (

            100
            * len(rss_values)
            / len(coverage_data)
        )

        result = {

            "Frequency_GHz":
                frequency,

            "Seed":
                seed,

            "Wavelength_mm":
                wavelength,

            "Additional_FSPL_dB":
                extra_path_loss,

            "RSS_Coverage":
                summary["rss_coverage"],

            "SINR_Coverage":
                summary["sinr_coverage"],

            "Joint_Coverage":
                summary["joint_coverage"],

            "Uncovered_Percentage":
                summary["uncovered_percentage"],

            "Valid_Signal_Percentage":
                valid_signal_percentage,

            "Median_RSS_dBm":
                rss_values.median(),

            "Median_SINR_dB":
                sinr_values.median(),

            "Outdoor_Cells":
                summary["outdoor_cells"],

            "Runtime_Seconds":
                summary["runtime_seconds"]
        }

        results.append(result)

        print(

            f"RSS Coverage: "
            f"{result['RSS_Coverage']:.2f}%"
        )

        print(

            f"SINR Coverage: "
            f"{result['SINR_Coverage']:.2f}%"
        )

        print(

            f"Joint Coverage: "
            f"{result['Joint_Coverage']:.2f}%"
        )

        print(

            f"Median RSS: "
            f"{result['Median_RSS_dBm']:.2f} dBm"
        )

        print(

            f"Median SINR: "
            f"{result['Median_SINR_dB']:.2f} dB"
        )

        # Save progress after each experiment

        pd.DataFrame(results).to_csv(

            OUTPUT / "frequency_raw_results.csv",

            index=False
        )


# ==========================================
# 9. GENERATE FREQUENCY SUMMARY
# ==========================================

raw_results = pd.DataFrame(results)

metrics = [

    "Wavelength_mm",

    "Additional_FSPL_dB",

    "RSS_Coverage",

    "SINR_Coverage",

    "Joint_Coverage",

    "Uncovered_Percentage",

    "Valid_Signal_Percentage",

    "Median_RSS_dBm",

    "Median_SINR_dB",

    "Runtime_Seconds"
]

summary = (

    raw_results

    .groupby("Frequency_GHz")[metrics]

    .mean()

    .reset_index()
)

variation = (

    raw_results

    .groupby(
        "Frequency_GHz"
    )["Joint_Coverage"]

    .agg(["min", "max"])

    .reset_index()

    .rename(columns={

        "min": "Joint_Coverage_Min",

        "max": "Joint_Coverage_Max"
    })
)

summary = summary.merge(

    variation,

    on="Frequency_GHz"
)

baseline = float(

    summary.loc[

        summary["Frequency_GHz"] == 3.5,

        "Joint_Coverage"

    ].iloc[0]
)

summary["Change_From_Baseline_pp"] = (

    summary["Joint_Coverage"]

    - baseline
)

summary.to_csv(

    OUTPUT / "frequency_comparison.csv",

    index=False
)


# ==========================================
# 10. COVERAGE COMPARISON CHART
# ==========================================

labels = [

    f"{frequency:g} GHz"

    for frequency
    in summary["Frequency_GHz"]
]

x = np.arange(len(labels))

width = 0.25

plt.figure(figsize=(11, 6))

plt.bar(

    x - width,

    summary["RSS_Coverage"],

    width,

    label="RSS Coverage",

    color="#76B900"
)

plt.bar(

    x,

    summary["SINR_Coverage"],

    width,

    label="SINR Coverage",

    color="#38bdf8"
)

plt.bar(

    x + width,

    summary["Joint_Coverage"],

    width,

    label="Joint Coverage",

    color="#f59e0b"
)

plt.xticks(
    x,
    labels
)

plt.ylim(
    0,
    105
)

plt.ylabel(
    "Outdoor Coverage (%)"
)

plt.xlabel(
    "Carrier Frequency"
)

plt.title(
    "Multi-Frequency Wireless Coverage Comparison"
)

plt.legend()

plt.grid(
    axis="y",
    alpha=0.2
)

plt.tight_layout()

plt.savefig(

    OUTPUT / "frequency_coverage.png",

    dpi=200
)

plt.close()


# ==========================================
# 11. SIGNAL QUALITY COMPARISON
# ==========================================

fig, axes = plt.subplots(

    1,

    2,

    figsize=(13, 5)
)

axes[0].plot(

    summary["Frequency_GHz"],

    summary["Median_RSS_dBm"],

    marker="o",

    color="#76B900",

    linewidth=2
)

axes[0].set_title(
    "Median RSS"
)

axes[0].set_xlabel(
    "Frequency (GHz)"
)

axes[0].set_ylabel(
    "RSS (dBm)"
)

axes[0].grid(
    alpha=0.25
)

axes[1].plot(

    summary["Frequency_GHz"],

    summary["Median_SINR_dB"],

    marker="o",

    color="#2563eb",

    linewidth=2
)

axes[1].set_title(
    "Median SINR"
)

axes[1].set_xlabel(
    "Frequency (GHz)"
)

axes[1].set_ylabel(
    "SINR (dB)"
)

axes[1].grid(
    alpha=0.25
)

fig.suptitle(
    "Signal Quality at Cells With Sampled Signals"
)

plt.tight_layout()

plt.savefig(

    OUTPUT / "frequency_signal_quality.png",

    dpi=200
)

plt.close()


# ==========================================
# 12. JOINT COVERAGE VARIATION
# ==========================================

mean_coverage = summary[
    "Joint_Coverage"
].to_numpy()

minimum = summary[
    "Joint_Coverage_Min"
].to_numpy()

maximum = summary[
    "Joint_Coverage_Max"
].to_numpy()

error = np.vstack([

    np.maximum(
        mean_coverage - minimum,
        0
    ),

    np.maximum(
        maximum - mean_coverage,
        0
    )
])

plt.figure(figsize=(9, 5))

plt.errorbar(

    summary["Frequency_GHz"],

    mean_coverage,

    yerr=error,

    marker="o",

    color="#76B900",

    linewidth=2,

    capsize=6
)

plt.xlabel(
    "Frequency (GHz)"
)

plt.ylabel(
    "Joint Coverage (%)"
)

plt.title(
    "Coverage Variation Across Two Random Seeds"
)

plt.ylim(
    0,
    105
)

plt.grid(
    alpha=0.25
)

plt.tight_layout()

plt.savefig(

    OUTPUT / "frequency_variation.png",

    dpi=200
)

plt.close()


# ==========================================
# 13. THEORETICAL PATH LOSS CHART
# ==========================================

plt.figure(figsize=(9, 5))

plt.bar(

    labels,

    summary["Additional_FSPL_dB"],

    color="#2563eb"
)

plt.ylabel(
    "Additional Free-Space Path Loss (dB)"
)

plt.title(
    "Theoretical Path Loss Relative to 3.5 GHz"
)

plt.grid(

    axis="y",

    alpha=0.25
)

plt.tight_layout()

plt.savefig(

    OUTPUT / "frequency_path_loss.png",

    dpi=200
)

plt.close()


# ==========================================
# 14. SELECT BEST FREQUENCY FOR COVERAGE
# ==========================================

best = summary.loc[

    summary["Joint_Coverage"].idxmax()
]

runtime = (
    time.perf_counter()
    - start_time
)

final_summary = {

    "frequencies_tested":
        FREQUENCIES,

    "random_seeds":
        SEEDS,

    "total_experiments":
        total_experiments,

    "best_frequency_ghz":
        float(best["Frequency_GHz"]),

    "best_joint_coverage":
        float(best["Joint_Coverage"]),

    "baseline_joint_coverage":
        baseline,

    "power_dbm_per_tower":
        POWER,

    "bandwidth_mhz":
        BANDWIDTH,

    "cell_size_m":
        CELL_SIZE,

    "samples_per_tower":
        SAMPLES,

    "runtime_seconds":
        runtime
}

with open(

    OUTPUT / "frequency_summary.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        final_summary,

        file,

        indent=4
    )


# ==========================================
# 15. FINAL RESULTS
# ==========================================

print("\n" + "=" * 60)

print("FINAL FREQUENCY COMPARISON RESULTS")

print("=" * 60)

print(

    summary[[

        "Frequency_GHz",

        "RSS_Coverage",

        "SINR_Coverage",

        "Joint_Coverage",

        "Change_From_Baseline_pp"

    ]].round(2).to_string(index=False)
)

print("\nBEST FREQUENCY FOR COVERAGE:")

print(

    f'{best["Frequency_GHz"]:g} GHz'
)

print(

    f'Joint Coverage: '
    f'{best["Joint_Coverage"]:.2f}%'
)

print(

    f"Total Runtime: {runtime:.2f} seconds"
)

print("\nResults saved to:")

print(OUTPUT)

print("\nGeographic map links:")

for frequency in FREQUENCIES:

    frequency_name = str(
        frequency
    ).replace(".", "_")

    print(

        f"http://localhost:8000/"
        f"frequency_results/{BATCH_ID}/"
        f"{frequency_name}GHz_seed_42/"
        f"live_map.html"
    )

print(

    "\nFrequency analysis completed successfully!"
)