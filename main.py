
from pathlib import Path

from knapsack import generate_knapsack
from qubo import knapsack_to_qubo
from brute_force import solve_brute_force
from qaoa_solver import solve_qaoa


def main():

    # Generate a fixed five-item instance
    weights, values, capacity = generate_knapsack(
        n=5,
        weight_range=(1, 5),
        value_range=(1, 10),
        seed=42
    )

    # Automatic QUBO conversion
    qubo, converter = knapsack_to_qubo(
        weights,
        values,
        capacity
    )

    n_qubits = qubo.get_num_binary_vars()

    print("0/1 Knapsack Problem")
    print("====================")
    print("Weights:", weights)
    print("Values:", values)
    print("Capacity:", capacity)
    print("Item variables:", len(weights))
    print("Auxiliary variables:", n_qubits - len(weights))
    print("Total qubits:", n_qubits)

    # Exact reference solution
    exact = solve_brute_force(
        weights,
        values,
        capacity
    )

    optimum = exact["objective"]

    print("\nBrute-force reference")
    print("=====================")
    print("Optimal solution:", exact["solution"])
    print("Optimal value:", optimum)
    print("Optimal weight:", exact["weight"])
    print(f"Runtime: {exact['runtime']:.6f} s")

    # Compare QAOA circuit depths
    for p in [1, 2]:

        result = solve_qaoa(
            qubo,
            converter,
            weights,
            values,
            capacity,
            p=p,
            shots=1024,
            maxiter=100,
            seed=42,
            optimal_value=optimum
        )

        print(f"\nManual QAOA, p={p}")
        print("====================")

        print("Gamma:", result["gammas"])
        print("Beta:", result["betas"])

        print("Expectation energy:",
              result["expectation_energy"])

        print("Optimizer evaluations:",
              result["evaluations"])

        print("Optimizer success:",
              result["optimizer_success"])

        print("Optimizer message:",
              result["optimizer_message"])

        if result["feasible"]:

            objective = result["objective"]

            gap = (
                100 * (optimum - objective) / optimum
                if optimum > 0 else 0
            )

            print("\nBest sampled solution:")
            print("Solution:", result["solution"])
            print("Value:", objective)
            print("Weight:", result["weight"])
            print(f"Optimality gap: {gap:.2f}%")

        else:

            print("No feasible solution was sampled.")

        print(
            f"Feasibility rate: "
            f"{100 * result['feasibility_rate']:.2f}%"
        )

        print(
            f"Optimal sampling probability: "
            f"{100 * result['optimal_probability']:.2f}%"
        )

        print(f"Runtime: {result['runtime']:.4f} s")

        # Display most frequent item configurations
        print("\nMost frequent item configurations:")

        for configuration, count in result["item_counts"].most_common(5):

            probability = (
                100 * count / result["total_shots"]
            )

            print(
                configuration,
                "| Count:", count,
                f"| Probability: {probability:.2f}%"
            )

        # Export example manual quantum circuit
        if p == 1:

            Path("results/plots").mkdir(
                parents=True,
                exist_ok=True
            )

            result["parameterized_circuit"].draw(
                output="mpl",
                filename="results/plots/circuit.png",
                fold=25
            )


if __name__ == "__main__":
    main()
