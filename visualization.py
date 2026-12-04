
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.patches import Patch
from pathlib import Path

from knapsack import (
    evaluate_objective,
    is_feasible
)


def plot_measurement_distribution(
    result,
    weights,
    values,
    capacity,
    optimal_value
):

    item_counts = result["item_counts"]
    total_shots = result["total_shots"]

    # Sort item configurations by measurement frequency
    sorted_counts = sorted(
        item_counts.items(),
        key=lambda item: item[1],
        reverse=True
    )

    selected = sorted_counts[:10]

    selected_keys = {
        configuration
        for configuration, _ in selected
    }

    # Include sampled optimal configurations even if
    # they are outside the ten most frequent states
    for configuration, count in sorted_counts[10:]:

        x = np.array([
            int(bit) for bit in configuration
        ])

        if (
            is_feasible(weights, x, capacity)
            and np.isclose(
                evaluate_objective(values, x),
                optimal_value
            )
            and configuration not in selected_keys
        ):

            selected.append((configuration, count))

    labels = []
    probabilities = []
    colors = []

    for configuration, count in selected:

        x = np.array([
            int(bit) for bit in configuration
        ])

        feasible = is_feasible(
            weights, x, capacity
        )

        value = evaluate_objective(values, x)

        labels.append(configuration)

        probabilities.append(
            100 * count / total_shots
        )

        if feasible and np.isclose(value, optimal_value):

            colors.append("seagreen")

        elif feasible:

            colors.append("steelblue")

        else:

            colors.append("indianred")

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.bar(
        labels,
        probabilities,
        color=colors,
        edgecolor="black",
        linewidth=0.5
    )

    ax.set_xlabel("Item configuration")
    ax.set_ylabel("Sampling probability [%]")

    ax.set_title(
        f"QAOA Measurement Distribution "
        f"(n={len(weights)}, p={result['p']})"
    )

    ax.legend(handles=[
        Patch(color="seagreen", label="Optimal"),
        Patch(color="steelblue", label="Feasible"),
        Patch(color="indianred", label="Infeasible")
    ])

    ax.grid(axis="y", alpha=0.25)

    plt.xticks(rotation=45)
    plt.tight_layout()

    Path("results/plots").mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        "results/plots/measurement_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_solution_quality(df):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5)
    )

    colors = {
        "Brute Force": "black",
        "QAOA p=1": "steelblue",
        "QAOA p=2": "seagreen"
    }

    markers = {
        "Brute Force": "o",
        "QAOA p=1": "s",
        "QAOA p=2": "^"
    }

    # Panel 1: best feasible objective
    for solver in colors:

        data = df[
            df["solver"] == solver
        ].sort_values("n_items")

        axes[0].plot(
            data["n_items"],
            data["objective"],
            marker=markers[solver],
            color=colors[solver],
            linestyle=(
                "--" if solver == "Brute Force"
                else "-"
            ),
            label=solver
        )

    axes[0].set_title("Best Feasible Solution")
    axes[0].set_xlabel("Number of items")
    axes[0].set_ylabel("Knapsack value")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    # Panel 2: optimal sampling probability
    for solver in ["QAOA p=1", "QAOA p=2"]:

        data = df[
            df["solver"] == solver
        ].sort_values("n_items")

        axes[1].plot(
            data["n_items"],
            data["optimal_probability_percent"],
            marker=markers[solver],
            color=colors[solver],
            label=solver
        )

    axes[1].set_title("Optimal Sampling Probability")
    axes[1].set_xlabel("Number of items")
    axes[1].set_ylabel("Probability [%]")
    axes[1].set_ylim(bottom=0)
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    item_sizes = sorted(df["n_items"].unique())

    for ax in axes:
        ax.set_xticks(item_sizes)

    fig.suptitle("Manual QAOA Performance Comparison")

    plt.tight_layout()

    Path("results/plots").mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        "results/plots/solution_quality.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)
