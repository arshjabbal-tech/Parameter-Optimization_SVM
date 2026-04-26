from src.data_loader import load_data, generate_samples
from src.svm_optimizer import random_search_svm
from src.evaluator import save_results
from src.plotter import plot_convergence
from src.plotter import plot_convergence, save_table_image
def main():
    # Load dataset
    X, y = load_data("data/dataset.csv")

    # Generate 10 samples
    samples = generate_samples(X, y, n_samples=3)

    results = []
    best_overall_acc = 0
    best_convergence = None

    for i, (X_train, X_test, y_train, y_test) in enumerate(samples):
        acc, params, convergence = random_search_svm(
            X_train, X_test, y_train, y_test, iterations=10
        )

        kernel, C, gamma = params

        results.append([
            f"S{i+1}",
            acc,
            kernel,
            C,
            gamma
        ])

        if acc > best_overall_acc:
            best_overall_acc = acc
            best_convergence = convergence

    # Save table
    save_results(results, "results/table_results.csv")
    save_results(results, "results/table_results.csv")

    save_table_image(
    "results/table_results.csv",
    "results/table_results.png"
     )

    plot_convergence(best_convergence, "results/convergence_plot.png")
    
    print("✅ Done! Results saved in /results folder")


if __name__ == "__main__":
    main()
