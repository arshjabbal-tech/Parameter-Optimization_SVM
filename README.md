# SVM Optimization on UCI Multi-Class Dataset

## Overview

This project implements Support Vector Machine (SVM) optimization on a multi-class dataset. The dataset is preprocessed and split into multiple training and testing samples, and SVM hyperparameters are optimized using a random search approach. The objective is to identify the best-performing model configuration for each sample and analyze convergence behavior.

## Features

* Multi-class classification using SVM
* Data preprocessing with feature scaling
* Generation of multiple train-test splits
* Hyperparameter optimization using random search
* Tracking of best accuracy and parameters for each sample
* Convergence graph for optimization progress
* Results saved in both CSV and image format

## Dataset Requirements

* The dataset must be in CSV format
* The last column should represent the target variable
* All other columns should be numerical features
* Any non-feature columns such as IDs should be removed
* Missing values should be handled before running the model

## Methodology

1. Load the dataset and preprocess it using standard scaling
2. Generate multiple random train-test splits (typically 70-30)
3. For each sample:

   * Train SVM models with randomly selected hyperparameters
   * Run optimization for a fixed number of iterations
   * Record the best accuracy and corresponding parameters
4. Track convergence using the best accuracy across iterations
5. Save results in structured format and generate visual outputs

## Hyperparameters Tuned

* Kernel: linear, rbf, poly
* C: randomly sampled within a defined range
* Gamma: randomly sampled within a defined range

## Outputs

### Table Results

The table below shows the best accuracy and corresponding parameters for each sample.

![Table Results](results/table_results.png)

### Convergence Plot

The convergence plot shows how the best accuracy evolves over iterations for the best-performing sample.

![Convergence Plot](results/convergence_plot.png)

## Installation and Usage

1. Install dependencies:
   pip install -r requirements.txt

2. Place the dataset file in the data folder as dataset.csv

3. Run the project:
   python main.py

## Notes

* The project assumes the last column of the dataset is the target variable
* Feature scaling is applied before training
* Results are automatically saved in the results directory
* The number of samples and iterations can be adjusted in main.py

## Future Improvements

* Implement advanced optimization techniques such as Grid Search, Genetic Algorithms, or Particle Swarm Optimization
* Add confusion matrix and classification report
* Use cross-validation for more robust evaluation
* Improve visualization and reporting format

## License

This project is intended for academic purposes.
