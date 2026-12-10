<div align="center">

<img src="assets/banner.png" alt="Autonomous Warehouse Robot" width="100%">

# 🤖 Autonomous Warehouse Robot

### Reinforcement Learning for Intelligent Navigation

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)
![Reinforcement Learning](https://img.shields.io/badge/Reinforcement_Learning-6C3483?style=for-the-badge)

**3 Algorithms · 3 Scenarios · 45 Experiments · 900,000 Episodes**

</div>

---

## Contents

[Overview](#project-overview) · [Algorithms](#reinforcement-learning-algorithms) · [Environment](#warehouse-environment) · [Mathematical formulation](#mathematical-formulation) · [Experimental design](#experimental-design) · [Results](#experimental-results) · [Simulator](#interactive-simulator) · [Installation](#installation) · [Usage](#usage) · [Reproducibility](#reproducibility)

## Project Overview

This project explores the application of reinforcement learning to autonomous robot navigation in a warehouse environment with static and dynamic obstacles.

The robot learns to navigate a warehouse, collect a package, and deliver it to a designated location while managing limited battery resources.

Three reinforcement learning algorithms are implemented, trained, and compared through a reproducible experimental framework.

## Project Objectives

- Design a warehouse environment for autonomous robot navigation.
- Formulate the problem using the Markov Decision Process framework.
- Implement and compare three reinforcement learning algorithms.
- Evaluate learning performance under different obstacle configurations.
- Develop an interactive simulator using pretrained policies.
- Analyze experimental results and computational performance.

## Reinforcement Learning Algorithms

| Algorithm | Approach | Main Characteristic |
|---|---|---|
| Q-Learning | Model-free | Direct learning from experience |
| Dyna-Q | Learning and planning | Real and simulated experiences |
| Prioritized Sweeping | Prioritized planning | Priority queue and predecessor updates |

## Warehouse Environment

The environment consists of a 10 × 10 grid containing fixed shelves, a starting position, a pickup location, and a delivery location.

The robot must complete its mission before running out of battery.

<div align="center">
  <img src="assets/almacen.png" width="75%" alt="Warehouse Environment">
  <p><em>10 × 10 warehouse environment.</em></p>
</div>

### Experimental Scenarios

| Scenario | Description |
|---|---|
| Scenario 1 | No additional obstacles |
| Scenario 2 | Five fixed additional obstacles |
| Scenario 3 | Dynamic obstacles that change during navigation |

## Mathematical Formulation

The problem is modeled using the Markov Decision Process (MDP) framework, $\mathcal{M}=(S,A,P,R,\gamma)$. The agent uses a compact observation of the environment rather than a fully Markov state.

- **States:** robot position, package status, battery level, and active obstacles.
- **Actions:** move up, down, left, right, pick up, and deliver.
- **Transitions:** determined by robot actions and environmental dynamics.
- **Rewards:** designed to encourage successful and efficient deliveries.
- **Objective:** maximize the expected discounted cumulative reward.

The environment observation contains position, package status, battery and active obstacles. The compact Q-table key omits battery; neither representation includes the time until the next dynamic obstacle event. These omissions limit the Markov property.

The learning objective is

$$
\max_\pi \mathbb{E}_\pi\left[\sum_{t=0}^{T-1}\gamma^t R_{t+1}\right].
$$

All three algorithms use epsilon-greedy exploration over valid actions. Q-Learning updates its action values directly; Dyna-Q adds ten simulated updates per real action; Prioritized Sweeping uses up to ten prioritized planning iterations.

### Reward Structure

| Event | Reward contribution |
|---|---:|
| Each action | -1 |
| Invalid action | -5 |
| Package pickup | +20 |
| Successful delivery | +100 |
| Battery depletion without delivery | -50 |

Reward contributions are cumulative.

## Experimental Design

| Parameter | Value |
|---|---:|
| Grid size | 10 × 10 |
| Initial battery | 100 |
| Learning rate (α) | 0.1 |
| Discount factor (γ) | 0.99 |
| Initial epsilon | 1.0 |
| Minimum epsilon | 0.05 |
| Epsilon decay | 0.9995 |
| Planning steps (Dyna-Q / Prioritized Sweeping) | 10 / up to 10 |
| Priority threshold (Prioritized Sweeping) | 0.001 |
| Random seeds | 42, 123, 456, 789, 2026 |
| Episodes per experiment | 20,000 |
| Total experiments | 45 |
| Total training episodes | 900,000 |

The full factorial design comprises 3 algorithms × 3 scenarios × 5 seeds = 45 runs. Results are summarized using the mean and sample standard deviation across five random seeds.

## Experimental Results

### Average Success Rate

| Algorithm | Scenario 1 | Scenario 2 | Scenario 3 |
|---|---:|---:|---:|
| Q-Learning | 95.08% | 91.70% | 48.30% |
| Dyna-Q | 93.06% | 72.72% | 49.37% |
| Prioritized Sweeping | **95.93%** | **93.89%** | **57.67%** |

<div align="center">
  <img src="assets/01_tasa_exito.png" width="95%" alt="Success Rate Comparison">
  <p><em>Average success rate across algorithms and scenarios.</em></p>
</div>


### Learning Performance

<div align="center">
  <img src="assets/08_curvas_aprendizaje_integradas.png" width="100%" alt="Learning Curves">
  <p><em>Learning performance across 20,000 training episodes.</em></p>
</div>

### Reward Evolution

<div align="center">
  <img src="assets/06_curvas_recompensa.png" width="100%" alt="Reward Evolution">
  <p><em>Average reward evolution across the three scenarios.</em></p>
</div>


### Dynamic Environment — Last 1,000 Training Episodes

| Algorithm | Overall Success | Final Success |
|---|---:|---:|
| Q-Learning | 48.30% | 54.54% |
| Dyna-Q | 49.37% | 59.66% |
| Prioritized Sweeping | **57.67%** | **64.36%** |

These results describe training performance rather than independent policy evaluation.

### Average Training Time

| Algorithm | Scenario 1 | Scenario 2 | Scenario 3 |
|---|---:|---:|---:|
| Q-Learning | 29.75 s | 54.33 s | 123.54 s |
| Dyna-Q | 410.95 s | 857.49 s | 853.88 s |
| Prioritized Sweeping | 12,125.21 s | 12,999.18 s | 6,707.76 s |

<div align="center">
  <img src="assets/12_tiempo_entrenamiento.png" width="95%" alt="Training Time">
  <p><em>Computational cost comparison on a logarithmic scale.</em></p>
</div>

### Key Findings

- Prioritized Sweeping achieved the highest average success rate across all three scenarios.
- Q-Learning had the lowest average training time in all three scenarios.
- Dynamic obstacles reduced the performance of all three algorithms.
- In these experiments, the strongest learning performance came with higher computational cost.

## Interactive Simulator

The graphical simulator allows users to:

- Select a reinforcement learning algorithm.
- Select an experimental scenario.
- Execute pretrained policies.
- Monitor battery level, rewards, steps, and mission status.
- Observe dynamic obstacle changes.
- Access an integrated experimental results dashboard.

The simulator uses fixed pretrained policies without additional online training. It requires a complete set of compatible trained models and experimental results in `resultados_dinamicos/`. Only load pickle files from trusted sources.

## Installation

Clone the repository:

```bash
git clone https://github.com/clifford3976/robot_almacen_rl.git
cd robot_almacen_rl
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```cmd
.venv\Scripts\activate
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Usage

### Launch the Simulator

```bash
python run_visualization.py
```

### Run the Complete Experimental Framework

```bash
python run_experiments.py --definitivo
```

**Note:** The complete experimental framework includes 900,000 training episodes. The original execution required approximately 47 hours and 28 minutes. Execution time depends on the available hardware.

### Display Available Experiment Options

```bash
python run_experiments.py --help
```

## Project Structure

```text
robot_almacen_rl/
│
├── agents/                 # Reinforcement learning algorithms
├── assets/                 # Project images and documentation visuals
├── graficas_resultados/    # Experimental plots
├── tests/                  # Validation tests
├── resultados_dinamicos/   # Experimental results and trained models
│
├── analisis_resultados.ipynb # Statistical analysis notebook
├── config.py               # Environment and learning parameters
├── environment.py          # Warehouse environment
├── dynamic_obstacles.py    # Dynamic obstacle management
├── pathfinding.py          # Pathfinding and feasibility analysis
├── trained_models.py       # Pretrained model management
├── run_experiments.py      # Experimental framework
├── run_visualization.py    # Simulator entry point
├── visualization.py        # Graphical interface
├── warehouse_sprites.py    # Visual components
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

## Reproducibility

The experimental framework uses five predefined random seeds, consistent learning parameters, and structured storage of trained models and experimental histories.

The project includes validation scripts for environment dynamics, learning algorithms, model storage, and statistical results. The reported success rates describe training episodes, not a held-out evaluation of the final policies. The notebook `analisis_resultados.ipynb` provides the statistical analysis and plots.

## Future Work

- Improve state representation by incorporating battery and temporal information.
- Optimize planning operations to reduce computational cost.
- Explore alternative exploration strategies.
- Evaluate pretrained policies independently in new warehouse environments.

## References

1. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction*. MIT Press.

2. Watkins, C. J. C. H., & Dayan, P. (1992). Q-Learning. *Machine Learning*, 8, 279–292.

3. Sutton, R. S. (1990). Integrated Architectures for Learning, Planning, and Reacting Based on Approximating Dynamic Programming. *Proceedings of the Seventh International Conference on Machine Learning*.

4. Moore, A. W., & Atkeson, C. G. (1993). Prioritized Sweeping: Reinforcement Learning with Less Data and Less Time. *Machine Learning*, 13, 103–130.

5. Wurman, P. R., D'Andrea, R., & Mountz, M. (2008). Coordinating Hundreds of Cooperative, Autonomous Vehicles in Warehouses. *AI Magazine*, 29(1), 9–19.

## Author

**Clifford Jeffrey Millien**

M.Sc. Student in Statistical Computing

Centro de Investigación en Matemáticas (CIMAT)  
Monterrey Unit, Mexico

Final Project — Reinforcement Learning, 2026

**GitHub:** [clifford3976](https://github.com/clifford3976)

---

<div align="center">

**Learning · Planning · Autonomous Navigation**

⭐ If you find this project interesting, consider starring the repository.

</div>
