
# AI-Driven 6G Network Digital Twin and Intelligent Radio Resource Optimization Using NVIDIA Sionna

**Author:** MUHAMMAD YASIR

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
| Modelled buildings | 625 |
| Outdoor cells | 3560 |
| RSS coverage | 99.63% |
| SINR coverage | 99.63% |
| Joint coverage | 99.63% |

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
| Candidate locations | 8 |
| Configurations tested | 28 |
| Baseline coverage | 99.92% |
| Optimized coverage | 100.00% |
| Improvement | 0.08 pp |

The baseline and selected configurations
are evaluated with a common verification
simulation.

This stage uses candidate enumeration,
not machine learning, to select the
best evaluated geographical configuration.


## 9. Multi-Frequency Analysis

| Frequency_GHz | RSS_Coverage | SINR_Coverage | Joint_Coverage | Median_RSS_dBm | Median_SINR_dB |
| --- | --- | --- | --- | --- | --- |
| 3.500 | 99.888 | 99.888 | 99.831 | -48.008 | 9.501 |
| 7.000 | 98.256 | 98.819 | 98.200 | -53.903 | 9.851 |
| 15.000 | 95.332 | 96.175 | 95.276 | -60.182 | 9.683 |
| 28.000 | 93.588 | 94.826 | 93.363 | -65.551 | 9.000 |

Best frequency for tested coverage:
3.50 GHz

Best evaluated joint coverage:
99.83%

These results compare propagation under
fixed experimental parameters and do
not constitute a complete comparison
between 5G and 6G communication standards.


## 10. Scientific Validation

| Validation Metric | Result |
|---|---:|
| Friis MAE | 0.02 dB |
| Friis RMSE | 0.03 dB |
| Mean bias | 0.01 dB |
| Maximum error | 0.13 dB |
| Sampled free-space cells | 100.00% |
| Coverage convergence difference | 0.00 pp |
| Random seed difference | 0.00 pp |

### Computational Benchmark

| Samples | Seed | RSS_Coverage | SINR_Coverage | Joint_Coverage | Runtime_Seconds | Outdoor_Cells |
| --- | --- | --- | --- | --- | --- | --- |
| 250000.000 | 42.000 | 99.100 | 99.213 | 99.100 | 1.410 | 889.000 |
| 1000000.000 | 42.000 | 100.000 | 100.000 | 100.000 | 1.154 | 889.000 |
| 2000000.000 | 42.000 | 100.000 | 100.000 | 100.000 | 1.181 | 889.000 |
| 2000000.000 | 43.000 | 100.000 | 100.000 | 100.000 | 0.977 | 889.000 |

The free-space test provides an analytical
consistency check.

The urban convergence experiment evaluates
sensitivity to the selected ray-sample
counts and random seeds.

These tests do not independently validate
the geographical model against field
measurements.


## 11. Experimental Figures

### Frequency Coverage

![Frequency Coverage](../geo_results/frequency_results/20261217_214159/frequency_coverage.png)

### Frequency Signal Quality

![Frequency Signal Quality](../geo_results/frequency_results/20261217_214159/frequency_signal_quality.png)

### Frequency Variation

![Frequency Variation](../geo_results/frequency_results/20261217_214159/frequency_variation.png)

### Frequency Path Loss

![Frequency Path Loss](../geo_results/frequency_results/20261217_214159/frequency_path_loss.png)

### Friis Validation

![Friis Validation](../validation_results/20261217_214428/friis_validation.png)

### Validation Convergence

![Validation Convergence](../validation_results/20261217_214428/validation_convergence.png)

### Validation Runtime

![Validation Runtime](../validation_results/20261217_214428/validation_runtime.png)

### Validation Seed Comparison

![Validation Seed Comparison](../validation_results/20261217_214428/validation_seed_comparison.png)



## 12. Software Environment

Python version: 3.12.10

Operating system: Windows

| Software Package | Version |
|---|---|
| sionna | 2.2.1 |
| sionna-rt | 2.2.1 |
| mitsuba | 3.9.1 |
| drjit | 1.5.0 |
| torch | 2.15.0 |
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| streamlit | 1.68.0 |
| folium | 1.0.0 |
| plotly | 7.2.0 |
| pyproj | 3.8.0 |
| shapely | 2.2.0 |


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
