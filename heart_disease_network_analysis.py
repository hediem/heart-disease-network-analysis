import argparse
import os
import pickle
import time
from itertools import combinations

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms.community import greedy_modularity_communities
from scipy.spatial.distance import pdist
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import PowerTransformer, RobustScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

def load_dataset(file_path, cache_path='cached_dataset_tree2.pkl'):
    start_time = time.time()
    try:
        print("Loading cached dataset...")
        with open(cache_path, 'rb') as f:
            df = pickle.load(f)
        print("Cached dataset loaded successfully!")
    except FileNotFoundError:
        print("Cached dataset not found. Loading from file...")
        df = pd.read_csv(file_path)
        with open(cache_path, 'wb') as f:
            pickle.dump(df, f)
        print("Dataset loaded and cached successfully!")
    end_time = time.time()
    print(f"Time taken to load dataset: {end_time - start_time:.2f} seconds")
    return df

def normalize_data(df_train, df_test, features, cache_path_train='cached_normalized_train_data_tree2.pkl', cache_path_test='cached_normalized_test_data_tree.pkl', scaler_type='standard', scaling_cache=True):
    start_time = time.time()

    # Choose the appropriate scaler based on scaler_type argument
    if scaler_type == 'standard':
        scaler = StandardScaler()
    elif scaler_type == 'robust':
        scaler = RobustScaler()
    elif scaler_type == 'power':
        scaler = PowerTransformer()
    else:
        raise ValueError("Invalid scaler type. Use 'standard', 'robust', or 'power'.")

    # Caching and loading preprocessed data
    if scaling_cache:
        try:
            print("Loading cached normalized train data...")
            with open(cache_path_train, 'rb') as f:
                data_train = pickle.load(f)
            print("Cached normalized train data loaded successfully!")
        except FileNotFoundError:
            print("Cached normalized train data not found. Normalizing train data...")
            data_train = scaler.fit_transform(df_train[features].values)
            with open(cache_path_train, 'wb') as f:
                pickle.dump(data_train, f)
            print("Train data normalization complete and cached!")

        try:
            print("Loading cached normalized test data...")
            with open(cache_path_test, 'rb') as f:
                data_test = pickle.load(f)
            print("Cached normalized test data loaded successfully!")
        except FileNotFoundError:
            print("Cached normalized test data not found. Normalizing test data...")
            data_test = scaler.transform(df_test[features].values)
            with open(cache_path_test, 'wb') as f:
                pickle.dump(data_test, f)
            print("Test data normalization complete and cached!")
    else:
        print("Normalizing without caching...")
        data_train = scaler.fit_transform(df_train[features].values)
        data_test = scaler.transform(df_test[features].values)

    end_time = time.time()
    print(f"Time taken to normalize data: {end_time - start_time:.2f} seconds")

    return data_train, data_test

def euclidean_distance(a, b):
    return np.linalg.norm(a - b)

def calculate_edges(data, df, threshold, cache_path='cached_edges_tree2.pkl'):
    start_time = time.time()
    try:
        print("Loading cached edges...")
        with open(cache_path, 'rb') as f:
            edges = pickle.load(f)
        print("Cached edges loaded successfully!")
    except FileNotFoundError:
        print("Cached edges not found. Calculating edges...")
        edges = []
        total_combinations = len(list(combinations(range(len(data)), 2)))
        count = 0

        for (i, j) in combinations(range(len(data)), 2):
            distance = euclidean_distance(data[i], data[j])
            weight = 1 / (distance + 1e-5)
            
            if weight >= threshold:
                if 'ID' in df.columns:
                    edges.append((df.iloc[i]['ID'], df.iloc[j]['ID'], weight))
                else:
                    print("Warning: 'ID' column not found in DataFrame!")
            count += 1
            if count % 1000 == 0:
                print(f"Processed {count}/{total_combinations} edge combinations...")

        with open(cache_path, 'wb') as f:
            pickle.dump(edges, f)
        print("Edges calculated and cached successfully!")
    end_time = time.time()
    print(f"Time taken to calculate edges: {end_time - start_time:.2f} seconds")
    return edges

def create_graph(df, edges):
    start_time = time.time()
    print("Creating graph...")
    G = nx.Graph()
    print("Adding nodes...")
    print("df",df)
    for index, row in df.iterrows():
        node_id = row['ID']  # Ensure 'ID' is a unique and hashable identifier
        G.add_node(node_id, Age=row['Age'], Sex=row['Sex'], ChestPainType=row['ChestPainType'],
                   RestingBP=row['RestingBP'], Cholesterol=row['Cholesterol'], FastingBS=row['FastingBS'],
                   MaxHR=row['MaxHR'], ExerciseAngina=row['ExerciseAngina'], HeartDisease=row.get('HeartDisease', None))
    print("Nodes added successfully!")

    print("Adding edges...")
    for edge in edges:
        G.add_edge(edge[0], edge[1], weight=edge[2])
    print("Edges added successfully!")
    end_time = time.time()
    print(f"Time taken to create graph: {end_time - start_time:.2f} seconds")
    return G

def set_edge_properties(G):
    start_time = time.time()
    print("Setting edge properties...")

    edge_colors = []
    edge_thickness = []
    for u, v, data in G.edges(data=True):
        heart_disease_u = G.nodes[u].get('HeartDisease', None)
        heart_disease_v = G.nodes[v].get('HeartDisease', None)
        
        if heart_disease_u == 1 and heart_disease_v == 1:
            edge_colors.append('red')
        elif heart_disease_u == 0 and heart_disease_v == 0:
            edge_colors.append('green')
        else:
            edge_colors.append('orange')

        chest_pain_type_u = G.nodes[u].get('ChestPainType', None)
        chest_pain_type_v = G.nodes[v].get('ChestPainType', None)
        
        if chest_pain_type_u == chest_pain_type_v:
            edge_thickness.append(2)  # Thicker line for similar ChestPainType
        else:
            edge_thickness.append(1)  # Thinner line for different ChestPainType

    print("Edge properties set successfully!")
    end_time = time.time()
    print(f"Time taken to set edge properties: {end_time - start_time:.2f} seconds")
    return edge_colors, edge_thickness

def calculate_centrality_measures(G, cache_path='cached_centralities_measures_tree2.pkl'):
    start_time = time.time()
    top_centrality_nodes = {}
    centralities = {}
    
    try:
        print("Loading cached centrality measures...")
        with open(cache_path, 'rb') as f:
            centralities = pickle.load(f)
        print("Cached centrality measures loaded successfully!")

        # Extract top centrality nodes from cached centralities
        for measure, values in centralities.items():
            if measure != 'modularity':
                sorted_nodes = sorted(values.items(), key=lambda item: item[1], reverse=True)[:1]
                top_centrality_nodes[measure] = [node for node, _ in sorted_nodes]

    except FileNotFoundError:
        print("Cached centrality measures not found. Calculating centrality measures...")

        print("Calculating closeness centrality...")
        centralities['closeness'] = nx.closeness_centrality(G)

        print("Calculating betweenness centrality...")
        centralities['betweenness'] = nx.betweenness_centrality(G)

        print("Calculating eigenvector centrality...")
        centralities['eigenvector'] = nx.eigenvector_centrality(G, max_iter=1000)

        print("Calculating degree centrality...")
        centralities['degree'] = nx.degree_centrality(G)

        print("Calculating modularity...")
        communities = greedy_modularity_communities(G)
        node_communities = {node: i for i, community in enumerate(communities) for node in community}
        centralities['modularity'] = node_communities

        with open(cache_path, 'wb') as f:
            pickle.dump(centralities, f)
        print("Centrality measures calculated and cached successfully!")

        # Calculate top centrality nodes
        for measure, values in centralities.items():
            if measure != 'modularity':
                sorted_nodes = sorted(values.items(), key=lambda item: item[1], reverse=True)[:1]
                top_centrality_nodes[measure] = [node for node, _ in sorted_nodes]

    except Exception as e:
        print(f"An error occurred: {e}")

    end_time = time.time()
    print(f"Time taken to calculate centrality measures: {end_time - start_time:.2f} seconds")
    return centralities, top_centrality_nodes

def integrate_centrality_measures(df, centralities):
    print("Integrating centrality measures into the dataframe...")
    for measure, values in centralities.items():
        df[measure] = df['ID'].map(values)
    print("Centrality measures integrated successfully!")
    return df

def calculate_risk_score(G, risk_threshold=0.0):
    start_time = time.time()
    risk_scores = {}

    print("Calculating risk scores...")
    for node in G.nodes:
        # if G.nodes[node].get('HeartDisease') == 0:  # Only consider healthy individuals
            neighbors = list(G.neighbors(node))
            if not neighbors:
                continue

            similarity_scores = []
            healthy_count = 0
            sick_count = 0
            for neighbor in neighbors:
                if G.nodes[neighbor].get('HeartDisease') == 1:  # Sick neighbors
                    similarity = G.edges[node, neighbor]['weight']  # Use the edge weight for similarity
                    similarity_scores.append(similarity)
                    sick_count += 1
                else:  # Healthy neighbors
                    healthy_count += 1

            if similarity_scores:
                avg_similarity = np.mean(similarity_scores)
                total_neighbors = healthy_count + sick_count
                if total_neighbors > 0:
                    weight = ((healthy_count / total_neighbors) * 1 + (sick_count / total_neighbors) * -1) * 100
                    risk_scores[node] = avg_similarity * weight
                    print(f"Calculated risk score for node {node}: {risk_scores[node]}")

    print("Risk scores calculated successfully!")
    end_time = time.time()
    print(f"Time taken to calculate risk scores: {end_time - start_time:.2f} seconds")

    high_risk_individuals = {node: score for node, score in risk_scores.items() if score <= risk_threshold}
    high_risk_individuals_sorted = sorted(high_risk_individuals.items(), key=lambda item: item[1], reverse=True)

    return risk_scores, high_risk_individuals_sorted

def draw_graph_with_risk_and_centralities(
    G,
    high_risk_individuals,
    top_centrality_nodes,
    pos_cache_path='cached_positions_tree.pkl',
    show_plot=True,
    save_path=None,
):
    start_time = time.time()
    print("Drawing the graph with risk scores and centralities...")
    plt.figure(figsize=(15, 15))

    try:
        print("Loading cached node positions...")
        with open(pos_cache_path, 'rb') as f:
            pos = pickle.load(f)
        print("Cached node positions loaded successfully!")
    except FileNotFoundError:
        print("Cached node positions not found. Calculating positions...")
        pos = nx.spring_layout(G)
        with open(pos_cache_path, 'wb') as f:
            pickle.dump(pos, f)
        print("Node positions calculated and cached successfully!")

    high_risk_node_ids = {node for node, _ in high_risk_individuals}

    node_colors = []
    for node in G.nodes:
        heart_disease_status = G.nodes[node].get('HeartDisease', None)
        if heart_disease_status == 1:
            node_colors.append('purple')
        elif node in high_risk_node_ids:
            node_colors.append('yellow')
        else:
            node_colors.append('blue')

    # Focus only on top closeness centrality nodes
    # top_nodes = set(top_centrality_nodes.get('betweenness', []))
    
    # node_size = [G.nodes[node].get('RestingBP', 10) if node not in top_nodes else G.nodes[node].get('RestingBP', 10) * 50 for node in G.nodes]
    node_size = [G.nodes[node].get('RestingBP', 10) for node in G.nodes]
    
    edge_colors, edge_thickness = set_edge_properties(G)

    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_size, alpha=0.7)
    nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=edge_thickness, alpha=0.5)

    # Create labels only for top centrality nodes
    # labels = {node: f"high betweenness" for node in top_nodes}
    # labels = {node: ""}
    # nx.draw_networkx_labels(G, pos,labels, font_size=12, font_color='black')

    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', label='Healthy', markersize=10, markerfacecolor='blue'),
        plt.Line2D([0], [0], marker='o', color='w', label='Heart Disease', markersize=10, markerfacecolor='purple'),
        plt.Line2D([0], [0], marker='o', color='w', label='High Risk', markersize=10, markerfacecolor='yellow'),
        plt.Line2D([0], [0], color='red', lw=2, label='Both Heart Disease'),
        plt.Line2D([0], [0], color='green', lw=2, label='Both Healthy'),
        plt.Line2D([0], [0], color='orange', lw=2, label='Mixed'),
    ]
    plt.legend(handles=legend_elements, loc='best')

    num_nodes = G.number_of_nodes()
    num_edges = G.number_of_edges()
    plt.title('Heart Disease Analysis Network with Risk Scores and Closeness Centrality\n'
              f'Number of nodes: {num_nodes}, Number of edges: {num_edges}')
    plt.xlabel('Nodes: blue - Healthy, purple - Heart Disease, yellow - High Risk\n'
               'Edges: red - Both Heart Disease, green - Both Healthy, orange - Mixed')

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Graph saved to {save_path} successfully!")
    if show_plot:
        plt.show()
        print("Graph displayed successfully!")
    else:
        plt.close()
    end_time = time.time()
    print(f"Time taken to draw graph: {end_time - start_time:.2f} seconds")

def train_and_evaluate_models(df, features, target, test_size=0.3, random_state=42):

    # #Test Train Split
    # X_train, X_test, y_train, y_test = train_test_split(df[features], df[target], test_size=0.3, random_state=42)

    # # Initialize LazyClassifier
    # clf = LazyClassifier(verbose=0,ignore_warnings=True, custom_metric=None)

    # # Train and Test across multiple models
    # models, predictions = clf.fit(X_train, X_test, y_train, y_test)
    # print(models)

    print("Splitting the data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(df[features], df[target], test_size=test_size, random_state=random_state)
    
    X_train_scaled, X_test_scaled = normalize_data(X_train, X_test, features)

    # Define models
    models = {
        'Decision Tree': DecisionTreeClassifier(random_state=random_state),
        'k-NN': KNeighborsClassifier(),
        'Random Forest': RandomForestClassifier(random_state=random_state),
        'SVM (Linear Kernel)': SVC(kernel='linear', random_state=random_state),
        'SVM (RBF Kernel)': SVC(kernel='rbf', random_state=random_state),
        'SVM (Polynomial Kernel)': SVC(kernel='poly', random_state=random_state),
        'SVM (Sigmoid Kernel)': SVC(kernel='sigmoid', random_state=random_state)
    }

    # Hyperparameters for Grid Search
    param_grid_dt = {
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'criterion': ['gini', 'entropy'],  # Try both Gini index and Entropy for splitting.
        'max_features': ['sqrt', 'log2', None],  # Try limiting the number of features considered for each split.
        'splitter': ['best', 'random']  # Try random splits as well as optimal splits.
    }

    param_grid_knn = {
        'n_neighbors': [3, 5, 7, 9, 11],  # Odd values to avoid ties, explore a range.
        'weights': ['uniform', 'distance'],  # Distance weights can help with classification.
        'p': [1, 2],  # 1 = Manhattan distance, 2 = Euclidean distance.
        'metric': ['minkowski', 'euclidean', 'manhattan'],  # Different distance metrics to try.
    }

    param_dist_rf = {
        'n_estimators': np.arange(50, 500, 50),   # More estimators may help for better performance.
        'max_depth': [10, 20, 30, None],  # Allowing for deeper trees can improve model performance.
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],  # Prevent overfitting by having a minimum number of samples per leaf.
        'max_features': ['sqrt', 'log2', None],  # Limit the number of features considered for splitting.
        'bootstrap': [True, False]  # Consider both using bootstrap sampling or not.
    }

    param_dist_svm = {
        'C': np.logspace(-3, 3, 7),  # Values for C from 0.001 to 1000
        'gamma': ['scale', 'auto'],
        'kernel': ['linear', 'rbf', 'poly', 'sigmoid'],
        'degree': [2, 3],  # Reduced degrees for polynomial kernel
        'coef0': [0.0, 0.1, 0.5],  # For 'poly' and 'sigmoid' kernels
    }

    # Store metrics and confusion matrices
    metrics = {}
    confusion_matrices = {}

    for model_name, model in models.items():
        print(f"Training the {model_name} model...")
        
        # Perform Grid Search for Random Forest and SVM (only)
        if model_name == 'Decision Tree':
            grid_search = GridSearchCV(model, param_grid_dt, cv=5, scoring='accuracy')
            grid_search.fit(X_train_scaled, y_train)
            model = grid_search.best_estimator_
            print(f"Best Parameters for Decision Tree: {grid_search.best_params_}")
        if model_name == 'k-NN':
            grid_search = GridSearchCV(model, param_grid_knn, cv=5, scoring='accuracy')
            grid_search.fit(X_train_scaled, y_train)
            model = grid_search.best_estimator_
            print(f"Best Parameters for k-NN: {grid_search.best_params_}")
        if model_name == 'Random Forest':
            random_search = RandomizedSearchCV(model, param_dist_rf, n_iter=50, cv=5, scoring='accuracy', random_state=random_state, n_jobs=-1)
            random_search.fit(X_train_scaled, y_train)
            model = random_search.best_estimator_
            print(f"Best Parameters for Random Forest: {random_search.best_params_}")
        elif model_name.startswith('SVM'):
            random_search = RandomizedSearchCV(model, param_dist_svm, n_iter=50, cv=5, scoring='accuracy', random_state=random_state, n_jobs=-1)
            random_search.fit(X_train_scaled, y_train)
            model = random_search.best_estimator_
            print(f"Best Parameters for {model_name}: {random_search.best_params_}")
        
        # Train the model
        model.fit(X_train_scaled, y_train)

        print(f"Predicting heart disease for the test set with {model_name}...")
        y_pred = model.predict(X_test_scaled)

        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        class_report = classification_report(y_test, y_pred)
        conf_matrix = confusion_matrix(y_test, y_pred)

        # Store metrics and confusion matrices
        metrics[model_name] = {
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': f1,
            'Classification Report': class_report
        }
        
        confusion_matrices[model_name] = conf_matrix
        
        print(f"{model_name} - Accuracy: {accuracy}, Precision: {precision}, Recall: {recall}, F1 Score: {f1}")
        print(f"{model_name} - Classification Report:\n{class_report}")
        print(f"{model_name} - Confusion Matrix:\n{conf_matrix}\n")

        # Cross-validation score (for model evaluation)
        cv_score = cross_val_score(model, X_train_scaled, y_train, cv=5)
        print(f"{model_name} - Cross-validation score: {cv_score.mean()}\n")

    return metrics, confusion_matrices


def export_analysis(df, G, metrics, confusion_matrices, centralities, risk_scores, high_risk_individuals, export_path='heart_disease_analysis.xlsx'):
    print("Exporting detailed analysis...")

    # Create a Pandas Excel writer using XlsxWriter as the engine.
    writer = pd.ExcelWriter(export_path, engine='xlsxwriter')

    # Write the DataFrame to the Excel file.
    df.to_excel(writer, sheet_name='Heart Disease Data', index=False)

    # Convert the graph to a DataFrame and export it.
    nodes_df = pd.DataFrame.from_dict(dict(G.nodes(data=True)), orient='index')
    nodes_df.reset_index(inplace=True)
    nodes_df.rename(columns={'index': 'ID'}, inplace=True)
    nodes_df.to_excel(writer, sheet_name='Graph Nodes', index=False)

    edges_df = nx.to_pandas_edgelist(G)
    edges_df.to_excel(writer, sheet_name='Graph Edges', index=False)

    # Export centralities
    for key, value in centralities.items():
        if isinstance(value, dict):
            centrality_df = pd.DataFrame.from_dict(value, orient='index', columns=[key])
            centrality_df.reset_index(inplace=True)
            centrality_df.rename(columns={'index': 'ID'}, inplace=True)
            centrality_df.to_excel(writer, sheet_name=f'Centrality_{key}', index=False)

    # Export risk scores with HeartDisease status
    risk_scores_data = []
    for node_id, score in risk_scores.items():
        heart_disease_status = G.nodes[node_id].get('HeartDisease')
        risk_scores_data.append({'ID': node_id, 'RiskScore': score, 'HeartDisease': heart_disease_status})
    risk_scores_df = pd.DataFrame(risk_scores_data)
    risk_scores_df.to_excel(writer, sheet_name='Risk Scores', index=False)


    # Export high-risk individuals
    high_risk_df = pd.DataFrame(high_risk_individuals, columns=['ID', 'RiskScore'])
    high_risk_df.to_excel(writer, sheet_name='High Risk Individuals', index=False)

    # Export model metrics
    metrics_df = pd.DataFrame(metrics).T
    metrics_df.to_excel(writer, sheet_name='Model Metrics')

    # Export confusion matrices
    for model_name, matrix in confusion_matrices.items():
        cm_df = pd.DataFrame(matrix, index=['Actual Negative', 'Actual Positive'], columns=['Predicted Negative', 'Predicted Positive'])
        sheet_name = f'Confusion Matrix {model_name}'
        if len(sheet_name) > 31:
            sheet_name = sheet_name[:30]
        cm_df.to_excel(writer, sheet_name=sheet_name)

    # Analyze percentage of diseased patients among high-risk individuals
    if not risk_scores_df.empty:
        high_risk_df = risk_scores_df[risk_scores_df['RiskScore'] <= 0]
        if not high_risk_df.empty:
            total_high_risk = len(high_risk_df)
            diseased_high_risk = high_risk_df['HeartDisease'].sum()
            disease_ratio = diseased_high_risk / total_high_risk * 100

            # Save summary analysis in a separate sheet
            summary_df = pd.DataFrame({
                'Metric': ['Total High Risk', 'Diseased in High Risk', 'Percentage Diseased'],
                'Value': [total_high_risk, diseased_high_risk, disease_ratio]
            })
            summary_df.to_excel(writer, sheet_name='Risk Score Summary', index=False)

    # Close the Pandas Excel writer and output the Excel file.
    writer.close()
    print(f"Detailed analysis exported to {export_path} successfully!")

# Function to drop unnecessary features
def drop_unnecessary_features(df, features, target, corr_threshold=0.002, collinearity_threshold=0.9):
    # Compute correlation matrix
    corr_matrix = df[features + [target]].corr()
    
    # Identify features with low correlation to the target
    low_corr_features = [col for col in features if abs(corr_matrix[target][col]) < corr_threshold]
    
    # Identify collinear features
    collinear_features = set()
    for col in features:
        if col not in collinear_features:
            correlated_features = corr_matrix.index[(abs(corr_matrix[col]) > collinearity_threshold) & (corr_matrix.index != col)]
            collinear_features.update(correlated_features)
    
    collinear_features = list(collinear_features)
    
    # Combine low correlation and collinearity for dropping
    features_to_drop = set(low_corr_features + collinear_features)
    retained_features = [col for col in features if col not in features_to_drop]
    
    return retained_features, features_to_drop

def visualize_histograms(df, features, export_dir):
    """
    Visualize histograms for the specified features and export the plots.
    """
    os.makedirs(export_dir, exist_ok=True)  # Ensure the export directory exists
    for feature in features:
        plt.figure(figsize=(8, 4))
        plt.hist(df[feature], bins=30, edgecolor='k')
        plt.title(f'Histogram of {feature}')
        plt.xlabel(feature)
        plt.ylabel('Frequency')
        plt.savefig(os.path.join(export_dir, f'histogram_{feature}.png'))  # Save plot
        plt.close()  # Close the figure to free memory

def export_histograms_text(df, features, export_dir):
    """
    Export histogram analysis for specified features as text.
    """
    os.makedirs(export_dir, exist_ok=True)  # Ensure the export directory exists
    with open(os.path.join(export_dir, 'histograms_report.txt'), 'w') as file:
        for feature in features:
            file.write(f'Histogram analysis for {feature}:\n')
            
            # Calculate basic histogram stats
            hist, bin_edges = np.histogram(df[feature], bins=30)
            mean = np.mean(df[feature])
            median = np.median(df[feature])
            std_dev = np.std(df[feature])
            
            file.write(f'  - Mean: {mean}\n')
            file.write(f'  - Median: {median}\n')
            file.write(f'  - Standard Deviation: {std_dev}\n')
            file.write(f'  - Histogram: {hist.tolist()}\n')
            file.write(f'  - Bin edges: {bin_edges.tolist()}\n\n')


# Add the fill_outliers_with_class_mean function
def fill_zeros_with_class_mean(df, feature, target):
    """
    Replace 0 values in a feature with the mean of their respective class.
    
    Parameters:
    - df (DataFrame): The dataset.
    - feature (str): The feature column to process.
    - target (str): The target column (class) for grouping.
    
    Returns:
    - DataFrame: The modified DataFrame with 0 values handled.
    """
    # Identify rows where the feature is 0
    zero_values = df[feature] == 0

    # Replace 0 values with the mean of the respective class
    for class_value in df[target].unique():
        class_mean = df.loc[df[target] == class_value, feature].mean()
        df.loc[zero_values & (df[target] == class_value), feature] = class_mean

    return df

def parse_args():
    parser = argparse.ArgumentParser(
        description='Heart Disease Prediction Using Patient Similarity Network Analysis and Machine Learning.'
    )
    parser.add_argument(
        '--data',
        default='heart_disease_data.csv',
        help='Path to the input CSV dataset (default: heart_disease_data.csv)',
    )
    parser.add_argument(
        '--output',
        default='heart_disease_analysis.xlsx',
        help='Path to the exported Excel report (default: heart_disease_analysis.xlsx)',
    )
    parser.add_argument(
        '--scaler',
        choices=['standard', 'robust', 'power'],
        default='standard',
        help='Feature normalization method (default: standard)',
    )
    parser.add_argument(
        '--edge-percentile',
        type=float,
        default=95.0,
        help='Percentile threshold for retaining top similarity edges (default: 95.0 for top 5%%)',
    )
    parser.add_argument(
        '--no-cache',
        action='store_true',
        help='Disable normalization pickle caching',
    )
    parser.add_argument(
        '--no-plot',
        action='store_true',
        help='Skip displaying the interactive Matplotlib window (useful in headless environments)',
    )
    parser.add_argument(
        '--save-graph',
        default=None,
        help='Optional path to save the rendered patient similarity network image (e.g. visualizations/network.png)',
    )
    return parser.parse_args()


def main():
    args = parse_args()
    file_path = args.data
    features = ['Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol', 'FastingBS', 'MaxHR', 'ExerciseAngina']
    target = 'HeartDisease'
    export_path = args.output

    # Load and clean dataset
    df = load_dataset(file_path)
    
    # Remove unnamed columns if present
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

    # Handle duplicate 'ID' columns, assuming the first 'ID' column is the correct one
    df = df.loc[:, ~df.columns.duplicated()]

    # Handle zero outliers by filling with class mean
    df = fill_zeros_with_class_mean(df, 'RestingBP', target)
    df = fill_zeros_with_class_mean(df, 'Cholesterol', target)

    # Split the data into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(df[features], df[target], test_size=0.3, random_state=42)
    
    # Normalize the data
    data_train, data_test = normalize_data(
        X_train,
        X_test,
        features,
        scaler_type=args.scaler,
        scaling_cache=not args.no_cache,
    )

    # Calculate pairwise distances and weights for train data
    pairwise_distances = pdist(data_train, 'euclidean')
    weights = 1 / (pairwise_distances + 1e-5)

    # Determine the threshold for the top similarity edges (default: top 5%)
    threshold = np.percentile(weights, args.edge_percentile)

    edges = calculate_edges(data_train, df.loc[X_train.index], threshold)
    G = create_graph(df.loc[X_train.index], edges)

    centralities, top_centrality_nodes = calculate_centrality_measures(G)
    df = integrate_centrality_measures(df, centralities)

    # Add centrality measures to features list
    centrality_features = ['closeness', 'betweenness', 'eigenvector', 'degree']
    features += centrality_features

    risk_scores, high_risk_individuals = calculate_risk_score(G)
    
    draw_graph_with_risk_and_centralities(
        G,
        high_risk_individuals,
        top_centrality_nodes,
        show_plot=not args.no_plot,
        save_path=args.save_graph,
    )

    metrics, confusion_matrices = train_and_evaluate_models(df, features, target)

    export_analysis(df, G, metrics, confusion_matrices, centralities, risk_scores, high_risk_individuals, export_path)
    
if __name__ == "__main__":
    main()