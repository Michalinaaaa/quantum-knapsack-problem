
import numpy as np

from itertools import product
from time import perf_counter

from knapsack import (
    evaluate_objective,
    calculate_weight,
    is_feasible
)


def solve_brute_force(
    weights,
    values,
    capacity,
    max_items=20
):
    """
    Solve the 0/1 Knapsack Problem using exhaustive search.

    Parameters:
        weights: Individual item weights.
        values: Individual item values.
        capacity: Maximum knapsack capacity.
        max_items: Maximum supported number of items.

    Returns:
        Dictionary containing the exact solution and statistics.
    """

    weights = np.asarray(weights)
    values = np.asarray(values)

    n = len(weights)

    # Validate problem dimensions
    if weights.shape != (n,) or values.shape != (n,):
        raise ValueError("Invalid problem dimensions.")

    if n > max_items:
        raise ValueError(
            f"Brute-force solver supports at most {max_items} items."
        )

    if capacity < 0:
        raise ValueError("Capacity cannot be negative.")

    # Start measuring execution time
    start_time = perf_counter()

    # Initialize the best solution
    best_solution = np.zeros(n, dtype=int)
    best_value = 0.0
    best_weight = 0

    evaluated_solutions = 0
    feasible_solutions = 0

    # Enumerate every binary configuration
    for bits in product([0, 1], repeat=n):

        x = np.array(bits, dtype=int)

        evaluated_solutions += 1

        # Calculate total selected weight
        weight = calculate_weight(weights, x)

        # Reject infeasible configurations
        if weight > capacity:
            continue

        feasible_solutions += 1

        # Calculate original knapsack objective
        value = evaluate_objective(values, x)

        # Update the best solution
        if value > best_value:

            best_solution = x.copy()
            best_value = value
            best_weight = weight

    # Stop measuring execution time
    runtime = perf_counter() - start_time

    return {
        "solver": "brute_force",
        "solution": best_solution,
        "objective": best_value,
        "weight": best_weight,
        "feasible": is_feasible(
            weights,
            best_solution,
            capacity
        ),
        "runtime": runtime,
        "evaluated_solutions": evaluated_solutions,
        "feasible_solutions": feasible_solutions,
        "parameters": {
            "max_items": max_items
        }
    }
