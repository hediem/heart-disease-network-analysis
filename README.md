
# Heart Disease Network Analysis

This project analyzes heart disease data to identify high-risk individuals using network analysis techniques. The main steps involve loading and normalizing the dataset, calculating edges based on Euclidean distance, creating a graph, and visualizing the network with risk scores.

## Table of Contents

- [Installation](#installation)
- [Usage](#usage)
- [Methodology](#methodology)
- [Files](#files)
- [Contributing](#contributing)
- [License](#license)

## Installation

1. Clone the repository:
    ```bash
    git clone https://github.com/hediem/heart-disease-network-analysis.git
    cd heart-disease-network-analysis
    ```

2. Create and activate a virtual environment (optional but recommended):
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3. Install the required packages:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

1. Place your heart disease dataset in the root directory and name it `heart_disease_data.csv`. The dataset should include columns such as `ID`, `Age`, `Sex`, `ChestPainType`, `RestingBP`, `Cholesterol`, `FastingBS`, `MaxHR`, `ExerciseAngina`, and `HeartDisease`.This project dataset was https://www.kaggle.com/datasets/rcratos/heart-disease-data-compiled-from-uci/data

2. Run the analysis:
    ```bash
    python main.py
    ```

3. The script will:
    - Load and normalize the dataset.
    - Calculate edges based on Euclidean distances.
    - Create a network graph.
    - Calculate risk scores for healthy individuals.
    - Visualize the network graph with risk scores.

## Methodology

1. **Loading Dataset**: The dataset is loaded from a CSV file. If a cached version exists, it loads from the cache to save time.

2. **Data Normalization**: The data is normalized using `MinMaxScaler`. Cached normalized data is used if available.

3. **Edge Calculation**: Edges between nodes are calculated based on Euclidean distances. Only edges within a certain threshold are considered.

4. **Graph Creation**: A network graph is created with nodes representing individuals and edges representing connections based on the calculated distances.

5. **Risk Score Calculation**: Risk scores for healthy individuals are calculated based on their connections to individuals with heart disease.

6. **Visualization**: The graph is visualized with nodes colored based on their health status and risk scores.

## Files

- `main.py`: Main script to run the analysis.
- `heart_disease_data.csv`: Dataset containing heart disease data (not included in the repository).
- `requirements.txt`: List of required Python packages.
- `cached_dataset.pkl`, `cached_normalized_data.pkl`, `cached_edges.pkl`, `cached_positions.pkl`: Cache files to store intermediate data (not included in the repository).

## Contributing

Contributions are welcome! Please create an issue or submit a pull request for any changes or additions.
