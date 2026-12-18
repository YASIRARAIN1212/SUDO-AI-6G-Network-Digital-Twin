## Author

**Developed by:** MUHAMMAD YASIR

**Project:** AI-Driven 6G Network Digital Twin SUDO AI

**Technology:** NVIDIA Sionna, Python, PyTorch


# AI-Driven 6G Network Digital Twin and Optimization

An independent wireless communication research project
using NVIDIA Sionna, Sionna RT, PyTorch and Python
for intelligent network planning, simulation,
optimization and scientific analysis.

## Project Overview

This project develops an AI-assisted network digital
twin for next-generation wireless communication research.

It combines physics-based radio propagation simulation,
machine learning, multi-tower optimization, antenna
analysis, geographic visualization and scientific
validation.

## Project Objectives

- Develop a wireless network digital twin.
- Simulate radio propagation in urban environments.
- Analyze RSS and SINR coverage.
- Optimize base station placement and height.
- Generate synthetic wireless communication datasets.
- Train AI models for coverage prediction.
- Perform AI-assisted network optimization.
- Investigate beamforming and adaptive beam selection.
- Analyze MIMO channel characteristics.
- Calculate theoretical channel capacity.
- Investigate frequency-dependent radio coverage.
- Visualize geographic network coverage.
- Develop an interactive research dashboard.
- Validate simulation reliability.

## Technologies

- Python 3.12
- NVIDIA Sionna
- Sionna RT
- PyTorch
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Streamlit
- OpenStreetMap
- Folium
- OSMnx
- GeoPandas
- Mitsuba
- Dr.Jit

## System Architecture

```mermaid
flowchart TD
    A[3D Urban Environment] --> B[Sionna Ray Tracing]
    B --> C[RSS and SINR Analysis]
    C --> D[Dataset Generation]
    D --> E[PyTorch AI Training]
    E --> F[AI-Assisted Optimization]
    F --> G[Physical Simulation Verification]
    G --> H[Research Dashboard]
    B --> I[Beamforming and MIMO]
    I --> J[Capacity Analysis]
    J --> H
```

## Advanced Research Phases

| Phase | Research Component |
|---|---|
| 8 | Advanced multi-tower optimization |
| 9 | Advanced dataset generation |
| 10 | Artificial intelligence and network optimization |
| 11 | Beamforming and MIMO analysis |
| 12 | Channel capacity and spectral efficiency |
| 13 | Real geographic network digital twin |
| 14 | Integrated dashboard and frequency analysis |
| 15 | Scientific validation and research reliability |

## Experimental Results

### Network Optimization

- Best joint coverage: 96.02%
- Best tower height among tested configurations: 50 m
- Optimization scenarios tested: 6

### Advanced Dataset

- Total scenarios: 72
- Total dataset records: 460,800

### Artificial Intelligence

- Coverage classification accuracy: 83.96%
- Balanced accuracy: 81.59%
- RSS mean absolute error: 5.01 dB
- SINR mean absolute error: 10.59 dB
- AI candidate ranking time: 0.26 seconds

The best AI-selected configuration matched the previous
physics-based coverage baseline. No additional coverage
improvement was observed in this experiment.

### Adaptive Beamforming

- Baseline coverage: 96.09%
- Best fixed beam coverage: 92.08%
- Adaptive beam coverage: 94.27%

Adaptive beam selection improved coverage relative to
the best fixed beam, but did not outperform the
omnidirectional baseline.

### MIMO Analysis

| Configuration | Average Effective Rank |
|---|---:|
| 1x1 | 1.0000 |
| 2x2 | 1.0000 |
| 4x4 | 1.0859 |

### Theoretical Channel Capacity at 40 dBm

| Configuration | Equal-Power Capacity (Mbps) |
|---|---:|
| 1x1 | 346.93 |
| 2x2 | 512.87 |
| 4x4 | 633.25 |

These capacity values represent theoretical simulation
estimates, not measured commercial network throughput.

## Installation

Create a Python 3.12 virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install project dependencies:

```bash
python -m pip install -r requirements.txt
```

Additional GPU drivers or CPU ray-tracing dependencies
may be required depending on the local system.

## Running the Project

Run the individual research scripts in phase order.

```bash
python main.py
python advanced_optimizer.py
python advanced_dataset.py
python advanced_ai.py
python beamforming.py
python adaptive_beamforming.py
python mimo_simulation.py
python capacity_analysis.py
```

Run the final dashboard using Streamlit:

```bash
python -m streamlit run final_dashboard.py
```

## Project Results

### 3D Urban Environment

![3D Urban Environment](screenshots/city_3d.png)

### Optimized Network Coverage

![Optimized Network](screenshots/best_network.png)

### Artificial Intelligence Training

![AI Training](screenshots/advanced_training.png)

### Geographic Digital Twin

![Geographic Digital Twin](screenshots/geographic_map.png)

### Research Dashboard

![Dashboard](screenshots/dashboard.png)

## Research Limitations

- Results are simulation-based.
- Training data is synthetically generated.
- Results depend on environmental and radio assumptions.
- The system is a 6G-oriented research prototype,
  not a deployed or standardized 6G network.
- Further validation using real-world measurements
  and unseen geographic environments is required.

## Future Research

- Intelligent reflecting surfaces.
- Reinforcement learning for network optimization.
- Massive MIMO.
- Multi-user resource allocation.
- Energy-efficient network optimization.
- Real-world measurement validation.
- Integration with future wireless network platforms.

## Acknowledgements

This independent research project uses NVIDIA Sionna.

Sionna repository:
https://github.com/NVlabs/sionna

Sionna documentation:
https://nvlabs.github.io/sionna/

OpenStreetMap data:
https://www.openstreetmap.org/

## Author

Muhammad Yasir

Independent 6G and Artificial Intelligence Research
Project.