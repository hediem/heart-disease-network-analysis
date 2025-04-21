# Heart Disease Network Analysis

This project analyzes heart disease data using network analysis and machine learning techniques. The main steps involve loading, preprocessing, and normalizing the dataset, building a network graph based on patient similarity, calculating network centralities and risk scores, training various classification models to predict heart disease, and evaluating their performance.

## Table of Contents

- [Installation](#installation)
- [Usage](#usage)
- [Methodology](#methodology)
- [Files](#files)
- [Contributing](#contributing)

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/hediem/heart-disease-network-analysis.git
   cd heart-disease-network-analysis
   ```

2. Create and activate a virtual environment (optional but recommended):

   ```bash
   python -m venv venv
   # On Windows use `venv\Scripts\activate`
   # On Linux/macOS use `source venv/bin/activate`
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
   _(Ensure `requirements.txt` includes pandas, numpy, networkx, matplotlib, scipy, seaborn, scikit-learn, joblib, openpyxl, xlsxwriter. `lazypredict` is used in commented-out code.)_

## Usage

1. Place your heart disease dataset in the root directory and name it `heart_disease_data.csv`. The dataset should include columns such as `ID`, `Age`, `Sex`, `ChestPainType`, `RestingBP`, `Cholesterol`, `FastingBS`, `MaxHR`, `ExerciseAngina`, and `HeartDisease`. This project used a dataset compiled from UCI, available [here](https://www.kaggle.com/datasets/rcratos/heart-disease-data-compiled-from-uci/data).

2. Run the analysis script:

   ```bash
   python main_tree_correct_normilization.py
   ```

3. The script will perform the following actions:
   - Load the dataset, utilizing caching for speed (`cached_dataset_tree2.pkl`).
   - Preprocess the data: Remove unnamed columns, handle duplicate IDs, and fill 0 values in `RestingBP` and `Cholesterol` with class means.
   - Split data into training and testing sets.
   - Normalize the specified features using `StandardScaler` (configurable to `RobustScaler` or `PowerTransformer`), utilizing caching (`cached_normalized_train_data_tree2.pkl`, `cached_normalized_test_data_tree.pkl`).
   - Calculate edges for the training data based on Euclidean distances and a percentile threshold (top 5%), utilizing caching (`cached_edges_tree2.pkl`).
   - Create a network graph using the training data.
   - Calculate centrality measures (closeness, betweenness, eigenvector, degree, modularity) for the graph nodes, utilizing caching (`cached_centralities_measures_tree2.pkl`).
   - Integrate centrality measures back into the main DataFrame.
   - Calculate risk scores for healthy individuals based on their connections to individuals with heart disease.
   - Visualize the network graph showing node health status, high-risk individuals, and edge properties, saving node positions to cache (`cached_positions_tree.pkl`).
   - Train and evaluate multiple machine learning models (Decision Tree, k-NN, Random Forest, SVM variants) using the features (including centralities), performing hyperparameter tuning (GridSearchCV/RandomizedSearchCV) and cross-validation.
   - Export a detailed analysis report including data, graph details, centralities, risk scores, model metrics, and confusion matrices to `heart_disease_analysis.xlsx`.
   - _Optionally (commented out):_ Visualize feature histograms and export text reports to the `visualizations` directory.
   - _Optionally (commented out):_ Use `LazyPredict` for a quick comparison of various classifiers.
   - _Optionally (commented out):_ Perform feature selection based on correlation and collinearity.

## Methodology

1.  **Load & Preprocess Data**: Load from CSV (`heart_disease_data.csv`), use caching. Clean data by removing unnamed/duplicate columns and handling zero values in 'RestingBP' and 'Cholesterol' by imputing with class-specific means.
2.  **Train/Test Split**: Divide the data for model training and evaluation.
3.  **Normalization**: Apply scaling (e.g., `StandardScaler`) to the features of training and testing sets, using caching.
4.  **Edge Calculation**: Compute Euclidean distances between training data points. Create edges for pairs with weights above a threshold (top 5% based on inverse distance), using caching.
5.  **Graph Creation**: Build a `networkx` graph using the training data nodes and calculated edges.
6.  **Centrality Measures**: Compute closeness, betweenness, eigenvector, degree, and modularity centralities for the graph nodes, using caching. Add these as features to the DataFrame.
7.  **Risk Score Calculation**: Assign a risk score to healthy nodes based on the average weight (similarity) of their connections to sick neighbors, weighted by the proportion of healthy vs. sick neighbors.
8.  **Visualization**: Draw the network graph using a spring layout (positions cached). Color nodes by health status (Healthy, Heart Disease, High Risk). Color edges based on the health status of connected nodes. Node size can represent features like 'RestingBP'.
9.  **Model Training & Evaluation**: Train Decision Tree, k-NN, Random Forest, and SVM classifiers on the normalized data (including centrality features). Optimize hyperparameters using GridSearch/RandomizedSearch. Evaluate models using accuracy, precision, recall, F1-score, classification reports, confusion matrices, and cross-validation.
10. **Export Results**: Save the processed data, graph structure, centrality scores, risk scores, model performance metrics, and confusion matrices to an Excel file (`heart_disease_analysis.xlsx`).

## Files

- `main_tree_correct_normilization.py`: Main Python script for the analysis.
- `heart_disease_data.csv`: Input dataset (user must provide).
- `requirements.txt`: List of required Python packages.
- `heart_disease_analysis.xlsx`: Output Excel file containing the detailed analysis results.
- `visualizations/` (Optional, if uncommented): Directory containing feature histogram plots and reports.
- Cache files (generated automatically):
  - `cached_dataset_tree2.pkl`
  - `cached_normalized_train_data_tree2.pkl`
  - `cached_normalized_test_data_tree.pkl`
  - `cached_edges_tree2.pkl`
  - `cached_centralities_measures_tree2.pkl`
  - `cached_positions_tree.pkl`

## Contributing

Contributions are welcome! Please create an issue or submit a pull request for any changes or additions.
