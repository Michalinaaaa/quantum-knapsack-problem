
import numpy as np

from collections import Counter
from time import perf_counter
from scipy.optimize import minimize

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector
from qiskit.primitives import StatevectorSampler

from knapsack import (
    evaluate_objective,
    calculate_weight,
    is_feasible
)

from ising import (
    qubo_to_ising,
    bitstring_to_solution
)


# ============================================================
# 1. Manual QAOA circuit construction
# ============================================================

def build_qaoa_circuit(hamiltonian, p=1):
    """
    Construct QAOA manually using H, RZ, RZZ and RX gates.
    """

    if p < 1:
        raise ValueError("QAOA depth must be positive.")

    n_qubits = hamiltonian.num_qubits
    circuit = QuantumCircuit(n_qubits)

    gammas = ParameterVector("gamma", p)
    betas = ParameterVector("beta", p)

    # Initialize uniform superposition
    circuit.h(range(n_qubits))

    for layer in range(p):

        gamma = gammas[layer]
        beta = betas[layer]

        # Cost operator
        for pauli, coefficient in hamiltonian.to_list():

            coefficient = float(coefficient.real)

            if any(operator not in "IZ" for operator in pauli):
                raise ValueError("Unsupported Hamiltonian term.")

            # Qiskit Pauli labels use reversed qubit ordering
            qubits = [
                i
                for i, operator in enumerate(reversed(pauli))
                if operator == "Z"
            ]

            # Single-qubit Z interaction
            if len(qubits) == 1:

                circuit.rz(
                    2 * gamma * coefficient,
                    qubits[0]
                )

            # Two-qubit ZZ interaction
            elif len(qubits) == 2:

                circuit.rzz(
                    2 * gamma * coefficient,
                    qubits[0],
                    qubits[1]
                )

            # Identity terms only introduce a global phase
            elif len(qubits) == 0:

                continue

            else:

                raise ValueError("Unsupported Hamiltonian term.")

        # Standard X mixer
        for qubit in range(n_qubits):

            circuit.rx(2 * beta, qubit)

    return circuit, gammas, betas


# ============================================================
# 2. Parameter binding
# ============================================================

def bind_parameters(circuit, gammas, betas, parameters):
    """
    Assign numerical gamma and beta values.
    """

    parameters = np.asarray(parameters, dtype=float)

    all_parameters = list(gammas) + list(betas)

    if parameters.shape != (len(all_parameters),):
        raise ValueError("Incorrect number of parameters.")

    parameter_map = dict(zip(
        all_parameters,
        parameters
    ))

    return circuit.assign_parameters(
        parameter_map,
        strict=False
    )


# ============================================================
# 3. Expectation energy calculation
# ============================================================

def expectation_energy(
    parameters,
    circuit,
    gammas,
    betas,
    hamiltonian,
    offset=0.0
):
    """
    Calculate exact expectation energy using
    local statevector simulation.
    """

    bound_circuit = bind_parameters(
        circuit,
        gammas,
        betas,
        parameters
    )

    state = Statevector.from_instruction(
        bound_circuit
    )

    energy = state.expectation_value(
        hamiltonian
    )

    return float(np.real(energy)) + offset


# ============================================================
# 4. COBYLA parameter optimization
# ============================================================

def optimize_parameters(
    hamiltonian,
    offset=0.0,
    p=1,
    maxiter=100
):
    """
    Optimize gamma and beta using SciPy COBYLA.
    """

    circuit, gammas, betas = build_qaoa_circuit(
        hamiltonian, p
    )

    # Scale gamma to account for large penalty coefficients
    scale = max(
        1.0,
        float(np.max(np.abs(hamiltonian.coeffs)))
    )

    parameter_scale = np.concatenate([
        np.full(p, scale),
        np.ones(p)
    ])

    # Initial parameters in scaled coordinates
    initial_parameters = np.full(2 * p, 0.5)

    def objective(parameters):

        angles = parameters / parameter_scale

        return expectation_energy(
            angles,
            circuit,
            gammas,
            betas,
            hamiltonian,
            offset
        )

    # Optimize circuit parameters
    result = minimize(
        objective,
        initial_parameters,
        method="COBYLA",
        options={
            "maxiter": maxiter,
            "rhobeg": 0.5
        }
    )

    # Recover physical circuit angles
    optimal_parameters = result.x / parameter_scale

    optimized_circuit = bind_parameters(
        circuit,
        gammas,
        betas,
        optimal_parameters
    )

    return {
        "circuit": optimized_circuit,
        "parameterized_circuit": circuit,
        "gammas": optimal_parameters[:p],
        "betas": optimal_parameters[p:],
        "expectation_energy": float(result.fun),
        "evaluations": result.nfev,
        "success": result.success,
        "message": str(result.message)
    }


# ============================================================
# 5. Quantum circuit measurement
# ============================================================

def sample_qaoa_circuit(circuit, shots=1024, seed=42):
    """
    Measure the optimized QAOA circuit using
    Qiskit's StatevectorSampler.
    """

    if shots <= 0:
        raise ValueError("Number of shots must be positive.")

    measured_circuit = circuit.copy()

    measured_circuit.measure_all()

    sampler = StatevectorSampler(
        default_shots=shots,
        seed=seed
    )

    result = sampler.run(
        [measured_circuit]
    ).result()[0]

    return result.data.meas.get_counts()


# ============================================================
# 6. Measurement decoding and solution evaluation
# ============================================================

def evaluate_measurements(
    counts,
    converter,
    weights,
    values,
    capacity,
    optimal_value=None
):
    """
    Decode QUBO measurements using Qiskit's converter
    and identify the best feasible item selection.
    """

    total_shots = sum(counts.values())

    if total_shots <= 0:
        raise ValueError("No measurement results.")

    best_solution = None
    best_value = None
    best_weight = None

    feasible_shots = 0
    optimal_shots = 0

    item_counts = Counter()

    for bitstring, count in counts.items():

        # Convert Qiskit bit ordering
        z = bitstring_to_solution(bitstring)

        # Automatically recover original item variables
        x = np.asarray(
            converter.interpret(z),
            dtype=int
        )

        # Aggregate identical item selections
        item_key = "".join(map(str, x))

        item_counts[item_key] += count

        # Independently verify feasibility
        if not is_feasible(weights, x, capacity):
            continue

        feasible_shots += count

        value = evaluate_objective(values, x)
        weight = calculate_weight(weights, x)

        # Keep the best feasible measured solution
        if best_value is None or value > best_value:

            best_solution = x.copy()
            best_value = value
            best_weight = weight

        # Count all feasible optimal item selections
        if optimal_value is not None:

            if np.isclose(value, optimal_value):
                optimal_shots += count

    return {
        "solution": best_solution,
        "objective": best_value,
        "weight": best_weight,
        "feasible": best_solution is not None,
        "feasibility_rate": feasible_shots / total_shots,
        "optimal_probability": (
            optimal_shots / total_shots
            if optimal_value is not None
            else None
        ),
        "item_counts": item_counts,
        "total_shots": total_shots
    }


# ============================================================
# 7. Complete manual QAOA solver
# ============================================================

def solve_qaoa(
    qubo,
    converter,
    weights,
    values,
    capacity,
    p=1,
    shots=1024,
    maxiter=100,
    seed=42,
    optimal_value=None
):
    """
    Solve the 0/1 Knapsack Problem using
    manually implemented QAOA.
    """

    start_time = perf_counter()

    # Convert QUBO to Ising
    hamiltonian, offset = qubo_to_ising(qubo)

    # Optimize variational parameters
    optimization = optimize_parameters(
        hamiltonian,
        offset=offset,
        p=p,
        maxiter=maxiter
    )

    # Sample optimized quantum circuit
    counts = sample_qaoa_circuit(
        optimization["circuit"],
        shots=shots,
        seed=seed
    )

    # Decode and evaluate measured solutions
    evaluation = evaluate_measurements(
        counts,
        converter,
        weights,
        values,
        capacity,
        optimal_value=optimal_value
    )

    runtime = perf_counter() - start_time

    return {
        "solver": f"qaoa_p{p}",
        "p": p,
        "n_qubits": hamiltonian.num_qubits,
        "shots": shots,
        "runtime": runtime,

        "gammas": optimization["gammas"],
        "betas": optimization["betas"],

        "expectation_energy": optimization["expectation_energy"],
        "evaluations": optimization["evaluations"],
        "optimizer_success": optimization["success"],
        "optimizer_message": optimization["message"],

        "circuit": optimization["circuit"],
        "parameterized_circuit": optimization["parameterized_circuit"],

        "counts": counts,

        **evaluation
    }
