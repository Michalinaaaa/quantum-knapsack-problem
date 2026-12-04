
import pandas as pd

from pathlib import Path

from knapsack import generate_knapsack
from qubo import knapsack_to_qubo
from brute_force import solve_brute_force
from qaoa_solver import solve_qaoa

from visualization import (
    plot_measurement_distribution,
    plot_solution_quality
)


def main():

    results = []

    item_sizes = [3, 5]
    depths = [1, 2]

    seed = 42
    shots = 1024
    maxiter = 100

    Path("results/plots").mkdir(
        parents=True,
        exist_ok=True
    )

    for n in item_sizes:

        # Generate reproducible instance
        weights, values, capacity = generate_knapsack(
            n=n,
            weight_range=(1, 5),
            value_range=(1, 10),
            seed=seed
        )

        # Automatic QUBO conversion
        qubo, converter = knapsack_to_qubo(
            weights,
            values,
            capacity
        )

        n_qubits = qubo.get_num_binary_vars()

        # Exact reference
        exact = solve_brute_force(
            weights,
            values,
            capacity
        )

        optimum = exact["objective"]

        results.append({
            "solver": "Brute Force",
            "n_items": n,
            "n_qubits": n_qubits,
            "p": None,
            "objective": optimum,
            "optimality_gap_percent": 0.0,
            "optimal_probability_percent": None,
            "runtime_seconds": exact["runtime"]
        })

        print(f"\nNumber of items: {n}")
        print(f"Number of qubits: {n_qubits}")
        print(f"Exact optimum: {optimum}")

        # Compare QAOA depths
        for p in depths:

            result = solve_qaoa(
                qubo,
                converter,
                weights,
                values,
                capacity,
                p=p,
                shots=shots,
                maxiter=maxiter,
                seed=seed,
                optimal_value=optimum
            )

            objective = result["objective"]

            if result["feasible"]:

                gap = (
                    100 * (optimum - objective) / optimum
                    if optimum > 0 else 0.0
                )

            else:

                gap = None

            probability = (
                100 * result["optimal_probability"]
            )

            results.append({
                "solver": f"QAOA p={p}",
                "n_items": n,
                "n_qubits": result["n_qubits"],
                "p": p,
                "objective": objective,
                "optimality_gap_percent": gap,
                "optimal_probability_percent": probability,
                "runtime_seconds": result["runtime"]
            })

            print(f"\nQAOA p={p}")
            print(f"Objective: {objective}")
            print(f"Optimality gap: {gap}")
            print(f"Optimal probability: {probability:.2f}%")
            print(f"Runtime: {result['runtime']:.4f} s")

            # Representative measurement distribution
            if n == 5 and p == 2:

                plot_measurement_distribution(
                    result,
                    weights,
                    values,
                    capacity,
                    optimum
                )

                result["parameterized_circuit"].draw(
                    output="mpl",
                    filename="results/plots/circuit.png",
                    fold=25
                )

    # Export experimental results
    df = pd.DataFrame(results)

    df.to_csv(
        "results/results.csv",
        index=False
    )

    # Generate performance comparison
    plot_solution_quality(df)

    print("\nBenchmark results")
    print("=================")
    print(df.to_string(index=False))

    print("\nResults saved successfully.")


if __name__ == "__main__":
    main()
