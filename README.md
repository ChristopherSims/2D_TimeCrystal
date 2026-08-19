

# 2D Time Crystal

Simulation of **Discrete Time Crystals (DTC)** on both 1D and 2D qubit lattices using [Google Cirq](https://quantumai.dev/cirq).

A discrete time crystal is a driven (Floquet) many-body system that exhibits subharmonic response — persistent oscillations at a fraction of the driving frequency — robust to perturbations and noise. This project constructs Floquet circuits on 1D chains and 2D square lattices, simulates them under configurable noise models, and visualises the resulting per-qubit polarizations as heatmaps.

> **Reference:** Mi et al., *"Time-crystalline eigenstate order on a quantum processor"*, Nature 601, 531–536 (2022).

## Repository Structure

| File | Description |
|---|---|
| `DTC_UTIL.py` | Core library: noise model, noisy simulator, and polarization analysis |
| `DTC_cirq_V2.py` | 1D and 2D Floquet circuit builders using PhasedXZGate and PhasedFSimGate |
| `2D_DTC.ipynb` | Jupyter notebook demonstrating full simulation runs in 1D and 2D |
| `LICENSE` | Project license |

## Quick Start

1. **Install dependencies:**

   ```bash
   pip install cirq cirq-google qsimcirq numpy sympy matplotlib scipy ipython jupyter
   ```

2. **Run the notebook:**

   ```bash
   jupyter notebook 2D_DTC.ipynb
   ```

   The notebook walks through:
   - Configuring a noise model (zero or non-zero error rates)
   - Building 1D and 2D Floquet DTC circuits
   - Simulating with and without disorder to demonstrate DTC order
   - Adding noise to show robustness of time-crystalline response

## Core Components

### `MyNoiseModel`

A composite Cirq noise model that applies **depolarizing**, **phase-damping**, and **amplitude-damping** channels after every gate operation, modelling realistic hardware errors.

### `DTC_Circuit_list`

Builds a 1D Floquet DTC circuit:

- **Initial state preparation** — Y gate on every qubit
- **Single-qubit rotation layer** — `PhasedXZGate` with imperfection parameter `g_value` and local field disorder `local_fields`
- **Two-qubit coupling layers** — `PhasedFSimGate` applied in alternating even/odd pairs along the chain

### `DTC_Circuit_list_2D`

Builds a 2D Floquet DTC circuit on a square lattice:

- **Initial state preparation** — Y gate on every qubit
- **Single-qubit rotation layer** — `PhasedXZGate` (same as 1D)
- **Two-qubit coupling layers** — `PhasedFSimGate` applied on a checkerboard sublattice pattern, coupling each site to its right, lower, and diagonal neighbours

### `simulate_dtc_circuit_list`

Steps through the longest circuit moment-by-moment using `cirq.Simulator` with an injected noise model, and records the probability distribution at each cycle boundary.

### `get_polarizations`

Computes per-qubit polarizations (marginal |0⟩ probability rescaled to [-1, +1]) from the simulated probability distributions. Supports autocorrelation relative to a specified initial state.

## Configuration Parameters

| Parameter | Default | Description |
|---|---|---|
| `sq` | 4 | Side length of the square qubit lattice |
| `N_QUBITS` | 16 | Total number of qubits (`sq * sq`) |
| `num_cycles` | 50 | Number of Floquet cycles to simulate |
| `g_value` | 0.9 | Pi-pulse imperfection parameter |
| `local_fields` | 0 or 1 | Local field disorder strength (scaled and shifted by pi) |
| `theta` | pi | ISWAP-like interaction angle |
| `phi` | pi | CPHASE-like interaction angle |
| `alpha` | pi | Pre-rotation Rz angle for PhasedFSimGate |
| `beta` | pi | Post-rotation Rz angle for PhasedFSimGate |
| `depolarizing_error_rate` | 0.00 | Depolarizing noise probability |
| `phase_damping_error_rate` | 0.00 | Phase-damping noise probability |
| `amplitude_damping_error_rate` | 0.00 | Amplitude-damping noise probability |

## License

See [LICENSE](LICENSE) for details.
