# 0/1 Knapsack Optimization using QAOA

## Overview

This project implements the Quantum Approximate Optimization Algorithm (QAOA) for solving the standard 0/1 Knapsack Problem using gate-based quantum computing.

The QAOA circuit and variational optimization workflow are implemented using Qiskit quantum gates and SciPy's COBYLA optimizer. Qiskit Optimization is used for automatic QUBO formulation, binary slack encoding and Ising Hamiltonian conversion.

## Installation

The project was developed using Python 3.11.

```bash
pip install -r requirements.txt
```

## Usage

Run the QAOA demonstration:

```bash
python main.py
```

Run the benchmark and generate visualizations:

```bash
python benchmark.py
```

## Experimental Results

### Configuration

| Parameter | Value |
|---|---|
| Problem sizes | 3, 5 items |
| QAOA depths | p = 1, 2 |
| Classical optimizer | COBYLA |
| Maximum optimizer evaluations | 100 |
| Measurement shots | 1024 |
| Random seed | 42 |
| Backend | Local statevector simulator |

### Benchmark Results

| Items | Qubits | Solver | Best value | Optimality gap | Optimal probability | Runtime [s] |
|---:|---:|---|---:|---:|---:|---:|
| 3 | 6 | Brute Force | 9 | 0% | — | 0.000104 |
| 3 | 6 | QAOA p=1 | 9 | 0% | 11.13% | 0.236870 |
| 3 | 6 | QAOA p=2 | 9 | 0% | 3.91% | 0.233174 |
| 5 | 8 | Brute Force | 16 | 0% | — | 0.000202 |
| 5 | 8 | QAOA p=1 | 16 | 0% | 3.13% | 0.249025 |
| 5 | 8 | QAOA p=2 | 16 | 0% | 9.08% | 0.331868 |

All four QAOA configurations sampled the exact optimal solution at least once.

Increasing circuit depth improved optimal sampling probability for the five-item instance but reduced it for the three-item instance. These results illustrate that increasing QAOA depth does not necessarily improve performance under a fixed classical optimization budget.

Optimal sampling probability includes all feasible optimal item selections, regardless of their auxiliary-bit representation.

### Measurement Distribution

![Measurement distribution](results/plots/measurement_distribution.png)

### Solution Quality

![Solution quality](results/plots/solution_quality.png)

### Manual QAOA Circuit

![QAOA circuit](results/plots/circuit.png)

## Project Structure

```text
quantum-knapsack-problem/
├── README.md
├── requirements.txt
├── .gitignore
├── main.py
├── knapsack.py
├── qubo.py
├── ising.py
├── brute_force.py
├── qaoa_solver.py
├── benchmark.py
├── visualization.py
└── results/
    ├── results.csv
    └── plots/
        ├── circuit.png
        ├── measurement_distribution.png
        └── solution_quality.png
```

## Validation and Limitations

The implementation was validated locally using 35 automated tests covering mathematical transformations, quantum circuit construction, Hamiltonian evolution, measurement decoding and solver correctness.

The experiments cover only two small problem instances. All results were obtained using local quantum simulation rather than actual quantum hardware.

COBYLA reached its evaluation limit in the five-item demonstration without satisfying its convergence criteria.

## Technologies

- Python
- Qiskit
- Qiskit Optimization
- NumPy
- SciPy
- pandas
- Matplotlib