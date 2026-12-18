from pathlib import Path
from urllib.parse import quote

import json
import os
import re
import sys
import platform
import importlib.metadata

import pandas as pd


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE = Path(__file__).resolve().parent

GEO = BASE / "geo_results"

OUTPUT = BASE / "final_report"

OUTPUT.mkdir(exist_ok=True)

AUTHOR = "MUHAMMAD YASIR"

TITLE = (
    "AI-Driven 6G Network Digital Twin "
    "and Intelligent Radio Resource "
    "Optimization Using NVIDIA Sionna"
)

print("Generating final research report...")


# ==========================================
# 2. LOAD JSON FILES
# ==========================================

def load_json(path):

    if path is None:

        return {}

    try:

        with open(

            path,

            "r",

            encoding="utf-8"

        ) as file:

            return json.load(file)

    except (OSError, ValueError):

        return {}


def latest_file(folder, filename):

    if not folder.exists():

        return None

    files = list(
        folder.rglob(filename)
    )

    if not files:

        return None

    return max(

        files,

        key=lambda item:
            item.stat().st_mtime
    )


# ==========================================
# 3. LOAD ALL RESEARCH RESULTS
# ==========================================

geo = load_json(

    GEO / "geographic_summary.json"
)

optimizer = load_json(

    GEO / "geo_optimization_summary.json"
)

metadata = load_json(

    GEO / "geo_metadata.json"
)

frequency_file = latest_file(

    GEO / "frequency_results",

    "frequency_summary.json"
)

frequency = load_json(
    frequency_file
)

validation_file = latest_file(

    BASE / "validation_results",

    "research_validation_summary.json"
)

validation = load_json(
    validation_file
)

friis = validation.get(

    "friis_validation",

    {}
)


# ==========================================
# 4. FORMAT RESEARCH VALUES
# ==========================================

def value(data, key, unit=""):

    result = data.get(key)

    if result is None:

        return "Not available"

    if isinstance(result, (float, int)):

        return f"{result:.2f}{unit}"

    return str(result)


def markdown_table(data):

    table = [

        "| " + " | ".join(
            map(str, data.columns)
        ) + " |",

        "| " + " | ".join(
            ["---"] * len(data.columns)
        ) + " |"
    ]

    for _, row in data.iterrows():

        cells = []

        for item in row:

            if pd.isna(item):

                text = "N/A"

            elif isinstance(item, float):

                text = f"{item:.3f}"

            else:

                text = str(item)

            cells.append(
                text.replace("|", "\\|")
            )

        table.append(

            "| "
            + " | ".join(cells)
            + " |"
        )

    return "\n".join(table)


# ==========================================
# 5. LOAD FREQUENCY COMPARISON TABLE
# ==========================================

frequency_table = (
    "Frequency comparison results "
    "not found."
)

if frequency_file is not None:

    comparison_file = (

        frequency_file.parent

        / "frequency_comparison.csv"
    )

    if comparison_file.exists():

        comparison = pd.read_csv(
            comparison_file
        )

        columns = [

            "Frequency_GHz",

            "RSS_Coverage",

            "SINR_Coverage",

            "Joint_Coverage",

            "Median_RSS_dBm",

            "Median_SINR_dB"
        ]

        available = [

            column for column in columns

            if column in comparison.columns
        ]

        frequency_table = markdown_table(

            comparison[available]
        )


# ==========================================
# 6. LOAD CONVERGENCE RESULTS
# ==========================================

convergence_table = (
    "Convergence results not found."
)

if validation_file is not None:

    convergence_file = (

        validation_file.parent

        / "convergence_results.csv"
    )

    if convergence_file.exists():

        convergence_table = markdown_table(

            pd.read_csv(convergence_file)
        )


# ==========================================
# 7. SOFTWARE ENVIRONMENT
# ==========================================

packages = [

    "sionna",

    "sionna-rt",

    "mitsuba",

    "drjit",

    "torch",

    "numpy",

    "pandas",

    "streamlit",

    "folium",

    "plotly",

    "pyproj",

    "shapely"
]

versions = {}

for package in packages:

    try:

        versions[package] = (

            importlib.metadata.version(package)
        )

    except importlib.metadata.PackageNotFoundError:

        versions[package] = "Not installed"

environment = {

    "python": sys.version,

    "operating_system": platform.system(),

    "platform": platform.platform(),

    "processor": platform.processor(),

    "package_versions": versions
}

environment_table = "\n".join(

    f"| {name} | {version} |"

    for name, version in versions.items()
)


# ==========================================
# 8. AI TRAINING CODE AUDIT
# ==========================================

ai_file = BASE / "advanced_ai.py"

audit_lines = []

if ai_file.exists():

    source = ai_file.read_text(

        encoding="utf-8",

        errors="replace"
    ).splitlines()

    pattern = re.compile(

        r"train_test_split|"
        r"random_split|"
        r"GroupShuffleSplit|"
        r"GroupKFold|"
        r"scenario|"
        r"StandardScaler|"
        r"fit_transform|"
        r"scaler\.fit",

        re.IGNORECASE
    )

    for number, line in enumerate(

        source,

        start=1
    ):

        if pattern.search(line):

            audit_lines.append(

                f"{number}: {line}"
            )

if audit_lines:

    audit = "\n".join(audit_lines)

else:

    audit = (

        "No matching training split lines found. "
        "Manual source review required."
    )

(

    OUTPUT / "ai_split_audit.txt"

).write_text(

    audit,

    encoding="utf-8"
)


# ==========================================
# 9. AUTOMATIC RESEARCH FIGURES
# ==========================================

figure_names = [

    "frequency_coverage.png",

    "frequency_signal_quality.png",

    "frequency_variation.png",

    "frequency_path_loss.png",

    "friis_validation.png",

    "validation_convergence.png",

    "validation_runtime.png",

    "validation_seed_comparison.png"
]

figure_section = []

for name in figure_names:

    matches = []

    if frequency_file:

        matches.extend(

            frequency_file.parent.glob(name)
        )

    if validation_file:

        matches.extend(

            validation_file.parent.glob(name)
        )

    for image in matches:

        relative = os.path.relpath(

            image,

            OUTPUT

        ).replace("\\", "/")

        label = name.replace(

            "_",

            " "

        ).replace(

            ".png",

            ""
        ).title()

        figure_section.append(

            f"### {label}\n\n"

            f"![{label}]({quote(relative)})\n"
        )

figures = "\n".join(
    figure_section
)

if not figures:

    figures = "No matching research figures found."


# ==========================================
# 10. GENERATE TECHNICAL REPORT
# ==========================================

report = f"""
# {TITLE}

**Author:** {AUTHOR}

**Project type:** Independent wireless
communications research prototype

**Status:** Technical report draft


## Abstract

This project presents a simulation-based
wireless network digital twin integrating
electromagnetic ray tracing, artificial
intelligence, antenna configuration analysis,
MIMO capacity estimation, geographic network
optimization and interactive visualization.

NVIDIA Sionna RT is used to calculate radio
propagation, received signal strength and
signal-to-interference-plus-noise ratio.

The system incorporates geographic building
information from OpenStreetMap and provides
an interactive Streamlit interface for
executing configurable network simulations.

The earlier advanced AI experiment used
460,800 simulation records from 72 scenarios
and achieved a recorded coverage classification
accuracy of 83.96%.

The maximum previously recorded theoretical
equal-power MIMO capacity was 633.25 Mbps
for the evaluated 4x4 configuration.

These findings represent simulation results
rather than measured field performance.


## 1. Introduction

Future wireless communication research requires
efficient methods for evaluating network
coverage, interference, antenna configurations
and deployment strategies.

Digital twin techniques provide a framework
for representing physical environments
computationally and examining wireless
network behavior before physical deployment.


## 2. Research Objectives

- Develop a wireless network simulation.
- Model signal propagation in urban environments.
- Evaluate RSS and SINR coverage.
- Generate simulation-based AI training data.
- Investigate intelligent tower optimization.
- Evaluate beamforming and MIMO configurations.
- Estimate theoretical network capacity.
- Construct a geographic digital twin.
- Compare different carrier frequencies.
- Implement interactive simulation controls.
- Evaluate physical consistency and numerical convergence.


## 3. Research Methodology

The project integrates NVIDIA Sionna RT,
Python, PyTorch, NumPy, Pandas, OpenStreetMap,
PyProj, Folium, Plotly and Streamlit.

Wireless propagation is evaluated using
ray-tracing-based radio maps.

Coverage classification is based on
defined signal-strength and SINR thresholds.

Candidate network configurations are
ranked according to joint outdoor coverage.

Multi-frequency experiments retain fixed
tower positions, transmission power,
bandwidth and antenna configuration.


## 4. Earlier Simulation Results

| Research Metric | Recorded Result |
|---|---:|
| Advanced dataset scenarios | 72 |
| Advanced training records | 460,800 |
| AI coverage accuracy | 83.96% |
| Balanced accuracy | 81.59% |
| RSS mean absolute error | 5.01 dB |
| SINR mean absolute error | 10.59 dB |
| Previous optimized joint coverage | 96.02% |
| AI ranking runtime | 0.26 seconds |

These values were recorded in earlier
experiments and must not be treated as
results from the new geographic scene.

AI generalization to unseen environments
requires additional validation.


## 5. Beamforming Evaluation

| Antenna Array | Joint Coverage (%) |
|---|---:|
| 1x1 | 96.1875 |
| 2x2 | 90.9375 |
| 4x4 | 90.5156 |
| 8x8 | 83.6563 |

The evaluated fixed multi-antenna
configurations did not exceed the
isotropic baseline coverage.

The earlier adaptive beam experiment
achieved 94.27% coverage compared with
92.08% for the best tested fixed beam
and 96.09% for the baseline.

These results do not establish that
larger arrays are inherently worse;
performance depends on antenna pattern,
precoding and propagation conditions.


## 6. MIMO and Capacity Analysis

| Configuration | Effective Rank | Equal-Power Capacity (Mbps) |
|---|---:|---:|
| 1x1 | 1.000000 | 346.930450 |
| 2x2 | 1.000000 | 512.865417 |
| 4x4 | 1.085938 | 633.248169 |

The recorded theoretical capacity
increased by approximately 82.52%
between the evaluated 1x1 and 4x4
configurations.

The effective-rank results suggest
limited spatial richness in the
tested channels.

Capacity estimates assume idealized
communication conditions.


## 7. Geographic Digital Twin

| Metric | Result |
|---|---:|
| Modelled buildings | {metadata.get("building_count", "N/A")} |
| Outdoor cells | {geo.get("total_outdoor_cells", "N/A")} |
| RSS coverage | {value(geo, "rss_coverage", "%")} |
| SINR coverage | {value(geo, "sinr_coverage", "%")} |
| Joint coverage | {value(geo, "joint_coverage", "%")} |

The geographic environment is constructed
from OpenStreetMap building footprints
and projected into a local metric
coordinate system.

Building heights and surface materials
are simplified where detailed information
is unavailable.

Geographic data attribution:
OpenStreetMap contributors, ODbL.


## 8. Geographic Network Optimization

| Metric | Result |
|---|---:|
| Candidate locations | {optimizer.get("candidate_count", "N/A")} |
| Configurations tested | {optimizer.get("configurations_tested", "N/A")} |
| Baseline coverage | {value(optimizer, "baseline_coverage", "%")} |
| Optimized coverage | {value(optimizer, "optimized_coverage", "%")} |
| Improvement | {value(optimizer, "improvement_pp", " pp")} |

The baseline and selected configurations
are evaluated with a common verification
simulation.

This stage uses candidate enumeration,
not machine learning, to select the
best evaluated geographical configuration.


## 9. Multi-Frequency Analysis

{frequency_table}

Best frequency for tested coverage:
{value(frequency, "best_frequency_ghz", " GHz")}

Best evaluated joint coverage:
{value(frequency, "best_joint_coverage", "%")}

These results compare propagation under
fixed experimental parameters and do
not constitute a complete comparison
between 5G and 6G communication standards.


## 10. Scientific Validation

| Validation Metric | Result |
|---|---:|
| Friis MAE | {value(friis, "mae_db", " dB")} |
| Friis RMSE | {value(friis, "rmse_db", " dB")} |
| Mean bias | {value(friis, "bias_db", " dB")} |
| Maximum error | {value(friis, "maximum_error_db", " dB")} |
| Sampled free-space cells | {value(friis, "sampled_percentage", "%")} |
| Coverage convergence difference | {value(validation, "convergence_difference_pp", " pp")} |
| Random seed difference | {value(validation, "random_seed_difference_pp", " pp")} |

### Computational Benchmark

{convergence_table}

The free-space test provides an analytical
consistency check.

The urban convergence experiment evaluates
sensitivity to the selected ray-sample
counts and random seeds.

These tests do not independently validate
the geographical model against field
measurements.


## 11. Experimental Figures

{figures}


## 12. Software Environment

Python version: {platform.python_version()}

Operating system: {platform.system()}

| Software Package | Version |
|---|---|
{environment_table}


## 13. Research Limitations

- Building heights and materials are simplified.
- No calibrated real-world propagation measurements
  have been incorporated.
- Candidate tower sites are not verified physical
  deployment locations.
- AI generalization requires scenario-separated
  evaluation and leakage auditing.
- Earlier AI models are not automatically valid
  on the new geographic environment.
- MIMO capacities represent theoretical estimates.
- Higher-frequency simulations explore possible
  research bands rather than a complete 6G system.
- Two random seeds provide only preliminary
  sensitivity assessment.


## 14. Future Research Opportunities

- Acquire and use calibrated building materials.
- Validate predictions against measured wireless data.
- Extend AI evaluation to unseen environments.
- Investigate wider bandwidth configurations.
- Implement optimized directional antenna precoding.
- Evaluate user mobility and handover behavior.
- Investigate additional 6G communication technologies.


## 15. Conclusion

The project demonstrates an integrated
wireless research workflow combining
geographic digital twins, electromagnetic
simulation, artificial intelligence,
network optimization and MIMO analysis.

The developed dashboard enables interactive
configuration of wireless experiments and
automated storage of research results.

The implementation provides a foundation
for further research in AI-assisted
wireless network planning.

Claims of deployment accuracy or generalizable
AI performance require additional independent
validation.


## References

1. F. Ait Aoudia, J. Hoydis, M. Nimier-David,
   S. Cammerer and A. Keller.
   Sionna RT: Technical Report, 2025.
   https://arxiv.org/abs/2504.21719

2. NVIDIA Sionna Documentation.
   https://nvlabs.github.io/sionna/

3. NVIDIA Sionna RT Radio Map Solvers.
   https://nvlabs.github.io/sionna/rt/api/radio_map_solvers.html

4. OpenStreetMap Copyright and License.
   https://www.openstreetmap.org/copyright

5. PyTorch Documentation.
   https://pytorch.org/docs/stable/

6. Streamlit Documentation.
   https://docs.streamlit.io/
"""


# ==========================================
# 11. SAVE FINAL REPORT
# ==========================================

report_file = (

    OUTPUT

    / "6G_Research_Report.md"
)

report_file.write_text(

    report,

    encoding="utf-8"
)


# ==========================================
# 12. SAVE RESEARCH EVIDENCE
# ==========================================

evidence = {

    "geographic_coverage":
        geo,

    "geographic_optimization":
        optimizer,

    "frequency_analysis":
        frequency,

    "research_validation":
        validation,

    "environment":
        environment
}

with open(

    OUTPUT / "research_evidence.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        evidence,

        file,

        indent=4
    )

with open(

    OUTPUT / "software_environment.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        environment,

        file,

        indent=4
    )


# ==========================================
# 13. REPORT COMPLETION
# ==========================================

print("\n" + "=" * 55)

print("FINAL TECHNICAL REPORT GENERATED")

print("=" * 55)

print("\nAuthor:", AUTHOR)

print("\nReport:", report_file)

print(

    "\nResearch evidence:",

    OUTPUT / "research_evidence.json"
)

print(

    "\nAI audit:",

    OUTPUT / "ai_split_audit.txt"
)

print(

    "\nEnvironment:",

    OUTPUT / "software_environment.json"
)

print("\nRESULTS CHECK")

print(
    "Geographic coverage:",
    "Found" if geo else "Missing"
)

print(
    "Geographic optimization:",
    "Found" if optimizer else "Missing"
)

print(
    "Frequency analysis:",
    "Found" if frequency else "Missing"
)

print(
    "Scientific validation:",
    "Found" if validation else "Missing"
)

print(

    "\nAI split audit requires "

    "manual review before publication."
)

print("\nTechnical report draft completed!")