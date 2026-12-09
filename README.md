# Heart Disease Prediction Using Network Analysis

[![Paper DOI](https://img.shields.io/badge/DOI-10.22108%2Fjcs.2025.144741.1161-082630.svg)](https://doi.org/10.22108/jcs.2025.144741.1161)
[![Journal](https://img.shields.io/badge/Journal-JComSec%20Vol.%2012%2C%20No.%201%20(2025)-1cb9c7.svg)](https://scholar.google.com/citations?view_op=view_citation&hl=en&user=6ilsOpEAAAAJ&citation_for_view=6ilsOpEAAAAJ:u5HHmVD_uO8C)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official code repository for the research paper:

> **Heart Disease Prediction Using Network Analysis**  
> **Hedieh Moshtaghi Mohammadzadeh** and **Fatemeh Bagheri**  
> *Journal of Computing and Security (JComSec)*, Vol. 12, No. 1, pp. 23–34, 2025  
> 📄 **DOI:** [10.22108/jcs.2025.144741.1161](https://doi.org/10.22108/jcs.2025.144741.1161) · 🎓 [Google Scholar](https://scholar.google.com/citations?view_op=view_citation&hl=en&user=6ilsOpEAAAAJ&citation_for_view=6ilsOpEAAAAJ:u5HHmVD_uO8C)

---

## Overview

Cardiovascular diseases remain a leading cause of mortality worldwide, making early and accurate risk prediction critical. This project implements a hybrid prediction framework that combines **complex network analysis (`NetworkX`)** with **machine learning classification models (`scikit-learn`)** on clinical heart disease data:

1. **Patient Similarity Network:** Constructs an undirected weighted graph where nodes represent patients and edges capture inverse Euclidean similarity across key clinical attributes (`Age`, `Sex`, `ChestPainType`, `RestingBP`, `Cholesterol`, `FastingBS`, `MaxHR`, `ExerciseAngina`), retaining the top 5% strongest connections.
2. **Graph & Centrality Feature Engineering:** Computes topological centrality metrics (**Closeness**, **Betweenness**, **Eigenvector**, **Degree**) and greedy modularity communities, then augments the tabular clinical features with these network-derived features.
3. **Neighbor-Based Risk Scoring:** Computes per-node risk scores based on edge-weighted proximity to diseased vs. healthy neighbors to flag high-risk individuals.
4. **Hybrid ML Classification & Evaluation:** Trains and tunes **Decision Tree**, **k-NN**, **Random Forest**, and **SVM** (Linear, RBF, Polynomial, Sigmoid) classifiers via Grid/Randomized Search with 5-fold cross-validation, exporting all graph data, centralities, risk scores, metrics, and confusion matrices to Excel.

```mermaid
flowchart LR
    A["UCI Heart Disease Dataset"] --> B["Cleaning & Class-Mean Zero Imputation"]
    B --> C["Train/Test Split & Feature Scaling"]
    C --> D["Patient Similarity Graph (Top 5% Edges)"]
    D --> E["NetworkX Centralities & Risk Scores"]
    E --> F["Feature Fusion (Clinical + Network)"]
    F --> G["ML Classifiers (DT, k-NN, RF, SVM)"]
    G --> H["Excel Report & Graph Visualizations"]
```

---

## Repository Structure

```text
.
├── heart_disease_network_analysis.py   # Main end-to-end network + ML pipeline
├── requirements.txt                    # Python dependencies (UTF-8)
├── CITATION.cff                        # GitHub citation metadata (JComSec 2025)
├── LICENSE                             # MIT License
├── scripts/
│   ├── baseline_ml_models.py           # Baseline ML models without network features
│   ├── comparison_correlation_models.py# Correlation-filtered baseline comparison
│   ├── create_heatmap.py               # Feature correlation heatmap generator
│   ├── create_scatter_matrix.py        # Pairwise clinical feature scatter plots
│   └── create_confusion_matrix.py      # Standalone confusion matrix plotter
├── visualizations/                     # Exploratory feature histograms & reports
└── archive/                            # Earlier experimental iterations & prototypes
```

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/hediem/heart-disease-network-analysis.git
cd heart-disease-network-analysis
```

### 2. Set Up a Virtual Environment & Install Dependencies

```bash
python -m venv venv
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Prepare the Dataset

Download the UCI-compiled Heart Disease dataset from [Kaggle (`heart-disease-data-compiled-from-uci`)](https://www.kaggle.com/datasets/rcratos/heart-disease-data-compiled-from-uci/data) and save it in the project root as `heart_disease_data.csv`.

Required columns:
`ID`, `Age`, `Sex`, `ChestPainType`, `RestingBP`, `Cholesterol`, `FastingBS`, `MaxHR`, `ExerciseAngina`, `HeartDisease`.

### 4. Run the Pipeline

```bash
python heart_disease_network_analysis.py
```

#### Optional CLI Arguments

```bash
# Run headless (no interactive window), save the rendered network graph, and specify output path
python heart_disease_network_analysis.py \
  --data heart_disease_data.csv \
  --output heart_disease_analysis.xlsx \
  --scaler standard \
  --edge-percentile 95 \
  --no-plot \
  --save-graph visualizations/patient_similarity_network.png
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--data` | `heart_disease_data.csv` | Path to the input CSV dataset |
| `--output` | `heart_disease_analysis.xlsx` | Path for the exported multi-sheet Excel report |
| `--scaler` | `standard` | Normalization method: `standard`, `robust`, or `power` |
| `--edge-percentile` | `95.0` | Similarity weight percentile threshold (`95.0` keeps top 5% edges) |
| `--no-cache` | `False` | Bypass cached normalized `.pkl` files |
| `--no-plot` | `False` | Skip interactive Matplotlib pop-up window |
| `--save-graph` | `None` | Optional file path to save the rendered network graph PNG |

### 5. Run Supporting Baseline / EDA Scripts

```bash
# Baseline ML classifiers (without network centrality features)
python scripts/baseline_ml_models.py

# Correlation heatmap & matrix export
python scripts/create_heatmap.py

# Clinical feature scatter matrix
python scripts/create_scatter_matrix.py
```

---

## Outputs

Running `heart_disease_network_analysis.py` produces a multi-sheet Excel workbook (`heart_disease_analysis.xlsx`) containing:

- **Heart Disease Data** — Preprocessed dataset enriched with centrality features
- **Graph Nodes & Graph Edges** — Patient similarity network node attributes and edge weights
- **Centrality Sheets** — Per-node `closeness`, `betweenness`, `eigenvector`, `degree`, and `modularity`
- **Risk Scores & High Risk Individuals** — Calculated neighbor-based risk scores and summary ratio
- **Model Metrics & Confusion Matrices** — Accuracy, Precision, Recall, F1 Score, Classification Reports, and Confusion Matrices across all 7 tuned classifiers

Exploratory feature distributions generated from the dataset are available in [`visualizations/`](visualizations/).

---

## Citation

If you use this repository or methodology in your research, please cite our paper:

```bibtex
@article{moshtaghi2025heart,
  title   = {Heart Disease Prediction Using Network Analysis},
  author  = {Moshtaghi Mohammadzadeh, Hedieh and Bagheri, Fatemeh},
  journal = {Journal of Computing and Security},
  volume  = {12},
  number  = {1},
  pages   = {23--34},
  year    = {2025},
  doi     = {10.22108/jcs.2025.144741.1161}
}
```

You can also use GitHub's **"Cite this repository"** button (powered by [`CITATION.cff`](CITATION.cff)) in the sidebar.

---

## License

This project is licensed under the [MIT License](LICENSE).
