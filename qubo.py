
import numpy as np

from qiskit_optimization import QuadraticProgram
from qiskit_optimization.converters import QuadraticProgramToQubo


def knapsack_to_qubo(weights, values, capacity, penalty=None):
    """
    Convert the 0/1 Knapsack Problem to QUBO
    using Qiskit Optimization.
    """

    weights = np.asarray(weights)
    values = np.asarray(values)

    if weights.ndim != 1 or values.ndim != 1:
        raise ValueError("Weights and values must be vectors.")

    if len(weights) == 0 or len(weights) != len(values):
        raise ValueError("Invalid problem dimensions.")

    if np.any(weights <= 0):
        raise ValueError("Weights must be positive.")

    if np.any(weights != np.floor(weights)):
        raise ValueError("Weights must be integers.")

    if capacity < 0 or int(capacity) != capacity:
        raise ValueError("Invalid capacity.")

    problem = QuadraticProgram("Knapsack")

    # Create binary item variables
    for i in range(len(weights)):
        problem.binary_var(name=f"x{i}")

    # Maximize total item value
    problem.maximize(linear=values)

    # Knapsack capacity constraint
    problem.linear_constraint(
        linear=weights,
        sense="<=",
        rhs=capacity,
        name="capacity"
    )

    # Sufficient penalty for integer weights
    if penalty is None:
        penalty = float(np.maximum(values, 0).sum() + 1)

    if penalty <= 0:
        raise ValueError("Penalty must be positive.")

    # Automatic slack encoding and QUBO conversion
    converter = QuadraticProgramToQubo(
        penalty=penalty
    )

    qubo = converter.convert(problem)

    return qubo, converter
