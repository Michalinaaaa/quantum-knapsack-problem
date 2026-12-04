
import numpy as np


def generate_knapsack(
    n,
    weight_range=(1, 10),
    value_range=(1, 20),
    capacity=None,
    capacity_ratio=0.5,
    seed=None
):
    ##Generate a random 0/1 Knapsack Problem.

    # Validate input parameters
    if not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("Number of items must be a positive integer.")

    if weight_range[0] <= 0 or weight_range[0] > weight_range[1]:
        raise ValueError("Invalid weight range.")

    if value_range[0] <= 0 or value_range[0] > value_range[1]:
        raise ValueError("Invalid value range.")

    if not 0 <= capacity_ratio <= 1:
        raise ValueError("Capacity ratio must be between 0 and 1.")

    # Initialize random number generator
    rng = np.random.default_rng(seed)

    # Generate item weights
    weights = rng.integers(
        weight_range[0],
        weight_range[1] + 1,
        size=n
    )

    # Generate item values
    values = rng.integers(
        value_range[0],
        value_range[1] + 1,
        size=n
    )

    # Calculate capacity if not explicitly provided
    if capacity is None:
        capacity = int(capacity_ratio * np.sum(weights))

    if not isinstance(capacity, (int, np.integer)) or capacity < 0:
        raise ValueError("Capacity must be a nonnegative integer.")

    return weights, values, int(capacity)


def validate_solution(x, n):
    ##Check whether x is a valid binary solution
    x = np.asarray(x)

    if x.shape != (n,):
        return False

    if not np.all((x == 0) | (x == 1)):
        return False

    return True


def evaluate_objective(values, x):
    ##Calculate the total value of selected items.

    if not validate_solution(x, len(values)):
        raise ValueError("Invalid binary solution.")

    x = np.asarray(x)
    values = np.asarray(values)

    return float(values @ x)


def calculate_weight(weights, x):
    ##Calculate the total weight of selected items.

    if not validate_solution(x, len(weights)):
        raise ValueError("Invalid binary solution.")

    x = np.asarray(x)
    weights = np.asarray(weights)

    return int(weights @ x)


def is_feasible(weights, x, capacity):
    ##Check whether a solution satisfies the capacity constraint.

    if not validate_solution(x, len(weights)):
        return False

    total_weight = calculate_weight(weights, x)

    return total_weight <= capacity
