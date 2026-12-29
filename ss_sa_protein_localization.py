#!/usr/bin/env python3
"""Scatter search + simulated annealing (SS+SA) for protein localization prediction.

Code for the article "Combining scatter search with simulated annealing for optimizing protein
localization prediction", Network Modeling Analysis in Health Informatics and
Bioinformatics 15, 106 (2026). https://doi.org/10.1007/s13721-026-00770-y

The model is a linear scorer: class scores = X W, prediction = argmax. W is found by
scatter search (population, reference set, pairwise combination) in which every combined
solution is improved by simulated annealing. The experiment compares six probability
distributions for generating the initial population.

The functions `simulated_annealing` and `scatter_search_sa` are unchanged from the original
research notebook. `fitness_function` returns the same value but uses NumPy instead of
scikit-learn, which is much faster. The command line, dataset download, random seeds and
result files were added for this release.

Usage:
    python ss_sa_protein_localization.py --dataset ecoli
    python ss_sa_protein_localization.py --dataset yeast
    python ss_sa_protein_localization.py --help
"""
import argparse
import io
import json
import os
import platform
import sys
import time
import urllib.request
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

DISTRIBUTIONS = ["normal", "uniform", "lognormal", "exponential", "gamma", "cauchy"]
DATASETS = {
    "ecoli": {
        "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/ecoli/ecoli.data",
        "features": ["mcg", "gvh", "lip", "chg", "aac", "alm1", "alm2"],
        "rows": 336,
    },
    "yeast": {
        "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/yeast/yeast.data",
        "features": ["mcg", "gvh", "alm", "mit", "erl", "pox", "vac", "nuc"],
        "rows": 1484,
    },
}
# Settings used in the article.
PARAMS = dict(population_size=25, ref_size=12, sa_temp=250, sa_cooling=0.98,
              sa_iterations=400, max_generations=20)
QUICK_PARAMS = dict(population_size=8, ref_size=4, sa_temp=250, sa_cooling=0.98,
                    sa_iterations=40, max_generations=2)

OUT_DIR = "results"


def save_figure(name):
    plt.savefig(os.path.join(OUT_DIR, name + ".png"), dpi=150, bbox_inches="tight")
    plt.close("all")


# =============================================================================
# Algorithm (from the original notebook)
# =============================================================================
def fitness_function(weights, X, y):
    labels = np.dot(X, weights)
    predicted_labels = np.argmax(labels, axis=1)
    return np.mean(predicted_labels == y)


def simulated_annealing(X, y, initial_solution, initial_temp, cooling_rate, max_iterations, track_convergence=False):
    current_solution = initial_solution.copy()
    current_fitness = fitness_function(current_solution, X, y)
    best_solution = current_solution.copy()
    best_fitness = current_fitness
    temp = initial_temp

    convergence_data = []

    for iteration in range(max_iterations):
        new_solution = current_solution + np.random.normal(0, 0.2, current_solution.shape)
        new_fitness = fitness_function(new_solution, X, y)

        if new_fitness > current_fitness or np.random.rand() < np.exp((new_fitness - current_fitness) / temp):
            current_solution = new_solution
            current_fitness = new_fitness
            if current_fitness > best_fitness:
                best_solution = current_solution.copy()
                best_fitness = current_fitness

        temp *= cooling_rate

        if track_convergence and iteration % 10 == 0:
            convergence_data.append({
                'iteration': iteration,
                'current_fitness': current_fitness,
                'best_fitness': best_fitness,
                'temperature': temp
            })

    return best_solution, best_fitness, convergence_data


def scatter_search_sa(X, y, n_features, n_classes, dist="normal",
                      population_size=20, ref_size=10,
                      sa_temp=200, sa_cooling=0.97, sa_iterations=300, max_generations=20,
                      track_progress=False):

    # Initialize population based on distribution
    if dist == "normal":
        population = [np.random.randn(n_features, n_classes) for _ in range(population_size)]
    elif dist == "uniform":
        population = [np.random.uniform(-1, 1, (n_features, n_classes)) for _ in range(population_size)]
    elif dist == "lognormal":
        population = [np.random.lognormal(0, 1, (n_features, n_classes)) for _ in range(population_size)]
    elif dist == "exponential":
        population = [np.random.exponential(1, (n_features, n_classes)) for _ in range(population_size)]
    elif dist == "gamma":
        population = [np.random.gamma(2, 1, (n_features, n_classes)) for _ in range(population_size)]
    elif dist == "cauchy":
        population = [np.random.standard_cauchy((n_features, n_classes)) for _ in range(population_size)]
    else:
        raise ValueError("Unknown distribution")

    scores = [fitness_function(sol, X, y) for sol in population]
    best_idx = np.argmax(scores)
    best_solution, best_fitness = population[best_idx], scores[best_idx]

    generation_data = []
    all_convergence_data = []

    for gen in range(max_generations):
        # Select reference set
        sorted_idx = np.argsort(scores)[::-1]
        ref_set = [population[i] for i in sorted_idx[:ref_size]]

        # Subset generation
        new_solutions = []
        for i in range(len(ref_set)):
            for j in range(i + 1, len(ref_set)):
                alpha = np.random.rand()
                child = alpha * ref_set[i] + (1 - alpha) * ref_set[j]
                new_solutions.append(child)

        # Improve with SA
        improved_solutions = []
        for sol in new_solutions:
            improved_sol, score, conv_data = simulated_annealing(
                X, y, sol, sa_temp, sa_cooling, sa_iterations,
                track_convergence=(track_progress and gen == 0)
            )
            improved_solutions.append((improved_sol, score))
            if score > best_fitness:
                best_solution, best_fitness = improved_sol, score

            if track_progress and gen == 0 and conv_data:
                all_convergence_data.extend(conv_data)

        # Update population
        population = ref_set + [s for s, _ in improved_solutions]
        population.append(best_solution)
        scores = [fitness_function(sol, X, y) for sol in population]

        if track_progress:
            generation_data.append({
                'generation': gen,
                'best_fitness': best_fitness,
                'avg_fitness': np.mean(scores),
                'std_fitness': np.std(scores)
            })

    return best_solution, best_fitness, generation_data, all_convergence_data


# =============================================================================
# Data
# =============================================================================
def load_dataset(name, path=None, drop_first_row=False):
    """Return a DataFrame: numeric attributes followed by a `class` column.

    Accepts the UCI `.data` file (whitespace separated, with a sequence name) or a
    comma separated file without the name column. Neither has a header line.
    """
    info = DATASETS[name]
    if path is None:
        path = name + ".data"
        if not os.path.exists(path):
            print(f"Downloading {info['url']}")
            try:
                raw = urllib.request.urlopen(info["url"], timeout=60).read()
            except Exception as error:
                sys.exit(f"Download failed ({error}). Get the file from {info['url']} "
                         f"and pass it with --data")
            with open(path, "wb") as f:
                f.write(raw)
    with open(path, encoding="utf-8") as f:
        text = f.read()

    columns = info["features"] + ["class"]
    if "," in text.splitlines()[0]:
        data = pd.read_csv(io.StringIO(text), header=None)
    else:
        data = pd.read_csv(io.StringIO(text), sep=r"\s+", header=None)
    if data.shape[1] == len(columns) + 1:
        data = data.iloc[:, 1:]
    if data.shape[1] != len(columns):
        sys.exit(f"{path}: expected {len(columns)} columns, found {data.shape[1]}")
    data.columns = columns
    data["class"] = data["class"].astype(str).str.strip()
    if len(data) != info["rows"]:
        print(f"[warn] {path} has {len(data)} rows, expected {info['rows']}")
    if drop_first_row:
        data = data.iloc[1:].reset_index(drop=True)
    return data


# =============================================================================
# Figures (from the original notebook, saved to files instead of shown)
# =============================================================================
def explore_dataset(data):
    """Comprehensive dataset exploration with visualizations"""
    print("=== DATASET EXPLORATION ===")
    print(f"Dataset shape: {data.shape}")
    print(f"Features: {data.shape[1]-1}, Samples: {data.shape[0]}")

    # Basic statistics
    print("\n--- Basic Statistics ---")
    print(data.describe())

    # Missing values
    print(f"\nMissing values: {data.isnull().sum().sum()}")

    # Class distribution
    target_col = data.columns[-1]
    class_counts = data[target_col].value_counts()
    print(f"\n--- Class Distribution ---")
    print(class_counts)

    # Create visualization plots
    fig = plt.figure(figsize=(20, 15))

    # 1. Class distribution
    plt.subplot(3, 4, 1)
    class_counts.plot(kind='bar', color='skyblue')
    plt.title('Class Distribution')
    plt.xlabel('Classes')
    plt.ylabel('Count')
    plt.xticks(rotation=45)

    # 2. Feature distributions (first 6 features)
    features = data.columns[:-1]
    for i, feature in enumerate(features[:6]):
        plt.subplot(3, 4, i+2)
        data[feature].hist(bins=30, alpha=0.7, color='lightcoral')
        plt.title(f'Distribution of {feature}')
        plt.xlabel(feature)
        plt.ylabel('Frequency')

    # 3. Correlation heatmap
    plt.subplot(3, 4, 8)
    numeric_data = data.select_dtypes(include=[np.number])
    correlation_matrix = numeric_data.corr()
    sns.heatmap(correlation_matrix.iloc[:10, :10], annot=False, cmap='coolwarm', center=0)
    plt.title('Feature Correlation Heatmap (first 10 features)')

    # 4. Boxplot for feature comparison
    plt.subplot(3, 4, 9)
    sample_features = features[:4] if len(features) >= 4 else features
    data[sample_features].boxplot()
    plt.title('Feature Value Ranges')
    plt.xticks(rotation=45)

    # 5. PCA visualization
    if len(features) > 2:
        plt.subplot(3, 4, 10)
        X_pca = data[features].values
        X_pca = StandardScaler().fit_transform(X_pca)
        pca = PCA(n_components=2)
        X_pca_2d = pca.fit_transform(X_pca)

        colors = plt.cm.tab10(np.linspace(0, 1, len(class_counts)))
        for i, class_name in enumerate(class_counts.index):
            mask = data[target_col] == class_name
            plt.scatter(X_pca_2d[mask, 0], X_pca_2d[mask, 1],
                       c=[colors[i]], label=class_name, alpha=0.6)
        plt.title('PCA Visualization (2D)')
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    # 6. Feature importance by variance
    plt.subplot(3, 4, 11)
    feature_vars = data[features].var().sort_values(ascending=False)
    feature_vars[:10].plot(kind='bar')
    plt.title('Top 10 Features by Variance')
    plt.xlabel('Features')
    plt.ylabel('Variance')
    plt.xticks(rotation=45)

    # 7. Statistical summary by class
    plt.subplot(3, 4, 12)
    class_means = data.groupby(target_col)[features[:5]].mean()
    sns.heatmap(class_means.T, annot=True, cmap='viridis', fmt='.2f')
    plt.title('Mean Feature Values by Class')
    plt.xlabel('Classes')
    plt.ylabel('Features')

    plt.tight_layout()
    save_figure("fig_dataset_overview")

    return correlation_matrix, class_counts


def visualize_algorithm_performance(results):
    """Create comprehensive performance visualizations"""
    print("\n=== ALGORITHM PERFORMANCE ANALYSIS ===")

    # Prepare data for visualization
    distributions = list(results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1']

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 1. Performance comparison bar chart
    ax1 = axes[0, 0]
    x = np.arange(len(distributions))
    width = 0.2

    for i, metric in enumerate(metrics):
        values = [results[dist][metric] for dist in distributions]
        ax1.bar(x + i*width, values, width, label=metric.capitalize())

    ax1.set_xlabel('Distributions')
    ax1.set_ylabel('Score')
    ax1.set_title('Performance Metrics Comparison')
    ax1.set_xticks(x + width * 1.5)
    ax1.set_xticklabels([d.capitalize() for d in distributions], rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Execution time comparison
    ax2 = axes[0, 1]
    times = [results[dist]['time'] for dist in distributions]
    colors = plt.cm.viridis(np.linspace(0, 1, len(distributions)))
    bars = ax2.bar(distributions, times, color=colors)
    ax2.set_xlabel('Distributions')
    ax2.set_ylabel('Time (seconds)')
    ax2.set_title('Execution Time Comparison')
    ax2.tick_params(axis='x', rotation=45)

    # Add value labels on bars
    for bar, time_val in zip(bars, times):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{time_val:.2f}s', ha='center', va='bottom')

    # 3. F1 Score ranking
    ax3 = axes[0, 2]
    f1_scores = [(dist, results[dist]['f1']) for dist in distributions]
    f1_scores.sort(key=lambda x: x[1], reverse=True)

    dist_names, f1_values = zip(*f1_scores)
    colors_ranked = plt.cm.RdYlGn(np.linspace(0.3, 1, len(f1_values)))
    bars = ax3.barh(range(len(f1_values)), f1_values, color=colors_ranked)
    ax3.set_yticks(range(len(f1_values)))
    ax3.set_yticklabels([d.capitalize() for d in dist_names])
    ax3.set_xlabel('F1 Score')
    ax3.set_title('F1 Score Ranking')

    # Add value labels
    for i, (bar, score) in enumerate(zip(bars, f1_values)):
        ax3.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                f'{score:.4f}', ha='left', va='center')

    # 4. Radar chart for best distribution
    ax4 = axes[1, 0]
    best_dist = max(results, key=lambda k: results[k]['f1'])
    best_metrics = [results[best_dist][metric] for metric in metrics]

    angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False)
    angles = np.concatenate((angles, [angles[0]]))
    best_metrics.append(best_metrics[0])

    ax4.plot(angles, best_metrics, 'o-', linewidth=2, label=f'{best_dist.capitalize()} (Best)')
    ax4.fill(angles, best_metrics, alpha=0.25)
    ax4.set_xticks(angles[:-1])
    ax4.set_xticklabels([m.capitalize() for m in metrics])
    ax4.set_ylim(0, 1)
    ax4.set_title(f'Best Distribution Performance Profile')
    ax4.grid(True)
    ax4.legend()

    # 5. Performance vs Time scatter plot
    ax5 = axes[1, 1]
    f1_scores = [results[dist]['f1'] for dist in distributions]
    times = [results[dist]['time'] for dist in distributions]

    scatter = ax5.scatter(times, f1_scores, s=100, c=range(len(distributions)),
                         cmap='viridis', alpha=0.7)

    for i, dist in enumerate(distributions):
        ax5.annotate(dist.capitalize(), (times[i], f1_scores[i]),
                    xytext=(5, 5), textcoords='offset points')

    ax5.set_xlabel('Execution Time (seconds)')
    ax5.set_ylabel('F1 Score')
    ax5.set_title('Performance vs Execution Time')
    ax5.grid(True, alpha=0.3)

    # 6. Statistical summary table
    ax6 = axes[1, 2]
    ax6.axis('tight')
    ax6.axis('off')

    # Create summary statistics
    summary_data = []
    for dist in distributions:
        row = [dist.capitalize(),
               f"{results[dist]['accuracy']:.4f}",
               f"{results[dist]['f1']:.4f}",
               f"{results[dist]['time']:.2f}s"]
        summary_data.append(row)

    table = ax6.table(cellText=summary_data,
                     colLabels=['Distribution', 'Accuracy', 'F1 Score', 'Time'],
                     cellLoc='center',
                     loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)
    ax6.set_title('Performance Summary Table')

    plt.tight_layout()
    save_figure("fig_distribution_comparison")


def visualize_convergence(generation_data, convergence_data, best_dist):
    """Visualize algorithm convergence"""
    if not generation_data and not convergence_data:
        return

    print(f"\n=== CONVERGENCE ANALYSIS FOR {best_dist.upper()} ===")

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 1. Generation progress
    if generation_data:
        ax1 = axes[0, 0]
        generations = [d['generation'] for d in generation_data]
        best_fitness = [d['best_fitness'] for d in generation_data]
        avg_fitness = [d['avg_fitness'] for d in generation_data]

        ax1.plot(generations, best_fitness, 'b-o', label='Best Fitness', linewidth=2)
        ax1.plot(generations, avg_fitness, 'r--s', label='Average Fitness', linewidth=2)
        ax1.fill_between(generations,
                        [d['avg_fitness'] - d['std_fitness'] for d in generation_data],
                        [d['avg_fitness'] + d['std_fitness'] for d in generation_data],
                        alpha=0.3, color='red', label='±1 Std Dev')

        ax1.set_xlabel('Generation')
        ax1.set_ylabel('Fitness Score')
        ax1.set_title('Evolution Progress Across Generations')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

    # 2. SA convergence
    if convergence_data:
        ax2 = axes[0, 1]
        iterations = [d['iteration'] for d in convergence_data]
        current_fitness = [d['current_fitness'] for d in convergence_data]
        best_fitness_sa = [d['best_fitness'] for d in convergence_data]

        ax2.plot(iterations, current_fitness, 'g-', label='Current Solution', alpha=0.7)
        ax2.plot(iterations, best_fitness_sa, 'b-', label='Best Solution', linewidth=2)
        ax2.set_xlabel('SA Iteration')
        ax2.set_ylabel('Fitness Score')
        ax2.set_title('Simulated Annealing Convergence')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    # 3. Temperature schedule
    if convergence_data:
        ax3 = axes[1, 0]
        temperatures = [d['temperature'] for d in convergence_data]
        ax3.plot(iterations, temperatures, 'r-', linewidth=2)
        ax3.set_xlabel('SA Iteration')
        ax3.set_ylabel('Temperature')
        ax3.set_title('Temperature Cooling Schedule')
        ax3.set_yscale('log')
        ax3.grid(True, alpha=0.3)

    # 4. Improvement rate
    if generation_data:
        ax4 = axes[1, 1]
        improvements = []
        for i in range(1, len(generation_data)):
            improvement = generation_data[i]['best_fitness'] - generation_data[i-1]['best_fitness']
            improvements.append(improvement)

        if improvements:
            ax4.bar(range(1, len(improvements)+1), improvements,
                   color=['green' if x > 0 else 'red' for x in improvements])
            ax4.set_xlabel('Generation')
            ax4.set_ylabel('Fitness Improvement')
            ax4.set_title('Fitness Improvement per Generation')
            ax4.grid(True, alpha=0.3)
            ax4.axhline(y=0, color='black', linestyle='-', alpha=0.5)

    plt.tight_layout()
    save_figure("fig_convergence")


def create_confusion_matrix_analysis(y_test, final_preds, label_map, best_dist):
    """Create detailed confusion matrix analysis - FIXED VERSION"""
    print(f"\n=== CONFUSION MATRIX ANALYSIS FOR {best_dist.upper()} ===")

    # Get unique classes present in test set
    unique_test_classes = np.unique(y_test)
    unique_pred_classes = np.unique(final_preds)
    all_classes = np.unique(np.concatenate([unique_test_classes, unique_pred_classes]))

    # Create class names for the classes actually present in the data
    reverse_label_map = {v: k for k, v in label_map.items()}
    class_names = [str(reverse_label_map[i]) for i in all_classes]

    print(f"Classes in test set: {unique_test_classes}")
    print(f"Classes in predictions: {unique_pred_classes}")
    print(f"Class names: {class_names}")

    cm = confusion_matrix(y_test, final_preds, labels=all_classes)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # 1. Confusion Matrix Heatmap
    ax1 = axes[0]
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=ax1)
    ax1.set_xlabel('Predicted')
    ax1.set_ylabel('Actual')
    ax1.set_title(f'Confusion Matrix - {best_dist.capitalize()}')

    # 2. Normalized Confusion Matrix
    ax2 = axes[1]
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    # Handle division by zero
    cm_normalized = np.nan_to_num(cm_normalized)
    sns.heatmap(cm_normalized, annot=True, fmt='.3f', cmap='Reds',
                xticklabels=class_names, yticklabels=class_names, ax=ax2)
    ax2.set_xlabel('Predicted')
    ax2.set_ylabel('Actual')
    ax2.set_title(f'Normalized Confusion Matrix - {best_dist.capitalize()}')

    plt.tight_layout()
    save_figure("fig_confusion_matrix")

    # Print classification report with correct labels
    print("\n--- Detailed Classification Report ---")
    print(classification_report(y_test, final_preds,
                              labels=all_classes,
                              target_names=class_names,
                              zero_division=0))


# =============================================================================
# Experiment
# =============================================================================
def run_one(job):
    """One full SS+SA run: one initialization distribution, one random seed."""
    dist, seed, X_train, y_train, X_test, y_test, n_classes, params = job
    np.random.seed(seed)
    start = time.time()
    W, train_fitness, generations, convergence = scatter_search_sa(
        X_train, y_train, X_train.shape[1], n_classes, dist=dist,
        track_progress=True, **params)
    pred = np.argmax(np.dot(X_test, W), axis=1)
    return {
        "distribution": dist, "seed": seed,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, average="weighted", zero_division=0),
        "recall": recall_score(y_test, pred, average="weighted", zero_division=0),
        "f1": f1_score(y_test, pred, average="weighted", zero_division=0),
        "train_accuracy": train_fitness,
        "time": time.time() - start,
        "predictions": pred, "generations": generations, "convergence": convergence,
    }


def main():
    global OUT_DIR
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="ecoli")
    parser.add_argument("--data", help="local copy of the dataset (default: download from UCI)")
    parser.add_argument("--out", help="output folder (default: results/<dataset>)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42],
                        help="seeds of the search; the train/test split always uses 42")
    parser.add_argument("--jobs", type=int, default=os.cpu_count(), help="parallel processes")
    parser.add_argument("--drop-first-row", action="store_true",
                        help="drop the first protein, as in the original notebook run (see README)")
    parser.add_argument("--quick", action="store_true", help="tiny settings, smoke test only")
    args = parser.parse_args()

    OUT_DIR = args.out or os.path.join("results", args.dataset)
    os.makedirs(OUT_DIR, exist_ok=True)
    plt.style.use("seaborn-v0_8")
    sns.set_palette("husl")

    data = load_dataset(args.dataset, args.data, args.drop_first_row)
    explore_dataset(data)

    labels, y = np.unique(data["class"].values, return_inverse=True)
    label_map = {label: i for i, label in enumerate(labels)}
    # As in the original notebook, the scaler is fitted on all proteins before splitting.
    X = StandardScaler().fit_transform(data.iloc[:, :-1].values)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"{len(data)} proteins, {len(labels)} classes, train {len(y_train)}, test {len(y_test)}")

    params = QUICK_PARAMS if args.quick else PARAMS
    jobs = [(d, s, X_train, y_train, X_test, y_test, len(labels), params)
            for s in args.seeds for d in DISTRIBUTIONS]
    runs = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for r in pool.map(run_one, jobs):
            runs.append(r)
            print(f"seed {r['seed']}  {r['distribution']:12s} accuracy {r['accuracy']:.4f}  "
                  f"F1 {r['f1']:.4f}  {r['time']:.0f}s", flush=True)

    columns = ["seed", "distribution", "accuracy", "precision", "recall", "f1",
               "train_accuracy", "time"]
    table = pd.DataFrame(runs)[columns].rename(columns={"time": "time_seconds"})
    table.round(4).to_csv(os.path.join(OUT_DIR, "per_run_metrics.csv"), index=False)
    summary = table.groupby("distribution", sort=False)[
        ["accuracy", "precision", "recall", "f1"]].agg(["mean", "std", "min", "max"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.round(4).to_csv(os.path.join(OUT_DIR, "summary_by_distribution.csv"))
    print("\n" + summary[["accuracy_mean", "accuracy_std", "f1_mean", "f1_std"]].round(4).to_string())

    # Detailed figures for the first seed. As in the article, the distribution shown is
    # the one with the highest F1 on the test set.
    first = {r["distribution"]: r for r in runs if r["seed"] == args.seeds[0]}
    best = max(first, key=lambda d: first[d]["f1"])
    visualize_algorithm_performance(first)
    visualize_convergence(first[best]["generations"], first[best]["convergence"], best)
    create_confusion_matrix_analysis(y_test, first[best]["predictions"], label_map, best)

    with open(os.path.join(OUT_DIR, "environment_and_config.json"), "w") as f:
        json.dump({
            "dataset": args.dataset, "proteins": len(data), "test_proteins": len(y_test),
            "drop_first_row": args.drop_first_row, "seeds": args.seeds, "split_seed": 42,
            "test_size": 0.2, "parameters": params,
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
        }, f, indent=2)
    print(f"\nResults written to {OUT_DIR}")


if __name__ == "__main__":
    main()
