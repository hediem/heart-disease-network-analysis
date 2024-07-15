import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from itertools import combinations
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import pickle
import time
from networkx.algorithms.community import modularity, greedy_modularity_communities
import json
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score

def load_dataset(file_path, cache_path='cached_dataset_tree.pkl'):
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

def normalize_data(df, features, cache_path='cached_normalized_data_tree.pkl'):
    start_time = time.time()
    try:
        print("Loading cached normalized data...")
        with open(cache_path, 'rb') as f:
            data = pickle.load(f)
        print("Cached normalized data loaded successfully!")
    except FileNotFoundError:
        print("Cached normalized data not found. Normalizing data...")
        scaler = MinMaxScaler()
        data = scaler.fit_transform(df[features].values)
        with open(cache_path, 'wb') as f:
            pickle.dump(data, f)
        print("Data normalization complete and cached!")
    end_time = time.time()
    print(f"Time taken to normalize data: {end_time - start_time:.2f} seconds")
    return data

def euclidean_distance(a, b):
    return np.linalg.norm(a - b)

def calculate_edges(data, df, threshold, cache_path='cached_edges_tree.pkl'):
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
            if distance <= threshold:  # Apply threshold
                # Ensure 'ID' is present in df and correctly indexed
                if 'ID' in df.columns:
                    edges.append((df.iloc[i]['ID'], df.iloc[j]['ID'], distance))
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
    for index, row in df.iterrows():
        G.add_node(row['ID'], Age=row['Age'], Sex=row['Sex'], ChestPainType=row['ChestPainType'],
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
        if G.nodes[u]['HeartDisease'] == 1 and G.nodes[v]['HeartDisease'] == 1:
            edge_colors.append('red')
        elif G.nodes[u]['HeartDisease'] == 0 and G.nodes[v]['HeartDisease'] == 0:
            edge_colors.append('green')
        else:
            edge_colors.append('orange')

        if G.nodes[u]['ChestPainType'] == G.nodes[v]['ChestPainType']:
            edge_thickness.append(2)  # Thicker line for similar ChestPainType
        else:
            edge_thickness.append(1)  # Thinner line for different ChestPainType

    print("Edge properties set successfully!")
    end_time = time.time()
    print(f"Time taken to set edge properties: {end_time - start_time:.2f} seconds")
    return edge_colors, edge_thickness

def calculate_centrality_measures(G, cache_path='cached_centralities_measures_tree.pkl'):
    start_time = time.time()
    try:
        print("Loading cached centrality measures...")
        with open(cache_path, 'rb') as f:
            centralities = pickle.load(f)
        print("Cached centrality measures loaded successfully!")
    except FileNotFoundError:
        print("Cached centrality measures not found. Calculating centrality measures...")
        centralities = {}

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
        node_communities = {}
        for i, community in enumerate(communities):
            for node in community:
                node_communities[node] = i
        centralities['modularity'] = node_communities

        with open(cache_path, 'wb') as f:
            pickle.dump(centralities, f)
        print("Centrality measures calculated and cached successfully!")
    end_time = time.time()
    print(f"Time taken to calculate centrality measures: {end_time - start_time:.2f} seconds")
    return centralities

def integrate_centrality_measures(df, centralities):
    print("Integrating centrality measures into the dataframe...")
    for measure, values in centralities.items():
        df[measure] = df['ID'].map(values)
    print("Centrality measures integrated successfully!")
    return df

def calculate_risk_score(G, risk_threshold=0.1):
    start_time = time.time()
    risk_scores = {}

    print("Calculating risk scores...")
    for node in G.nodes:
        if G.nodes[node]['HeartDisease'] == 0:  # Only consider healthy individuals
            neighbors = list(G.neighbors(node))
            if not neighbors:
                continue

            similarity_scores = []
            healthy_count = 0
            sick_count = 0
            for neighbor in neighbors:
                if G.nodes[neighbor]['HeartDisease'] == 1:  # Sick neighbors
                    similarity = 1 / (1 + G.edges[node, neighbor]['weight']) * 100  # Use the edge weight for similarity
                    similarity_scores.append(similarity)
                    sick_count += 1
                else:  # Healthy neighbors
                    healthy_count += 1

            if similarity_scores:
                avg_similarity = np.mean(similarity_scores)
                # Calculate weight based on the percentage of healthy and sick neighbors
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

def draw_graph_with_risk(G, risk_scores, high_risk_individuals, pos_cache_path='cached_positions_tree.pkl'):
    start_time = time.time()
    print("Drawing the graph with risk scores...")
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

    # Extract node IDs from high_risk_individuals
    high_risk_node_ids = {node for node, _ in high_risk_individuals}

    node_colors = []
    for node in G.nodes:
        if G.nodes[node]['HeartDisease'] == 1:
            node_colors.append('purple')  # Sick
        elif node in high_risk_node_ids:
            node_colors.append('yellow')  # High-risk
        else:
            node_colors.append('blue')  # Healthy

    node_size = [G.nodes[node]['RestingBP'] for node in G.nodes]  # Adjust scaling as necessary
    edge_colors, edge_thickness = set_edge_properties(G)

    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_size, alpha=0.7)
    nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=edge_thickness, alpha=0.5)

    # Adding legend
    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', label='Healthy', markersize=10, markerfacecolor='blue'),
        plt.Line2D([0], [0], marker='o', color='w', label='Heart Disease', markersize=10, markerfacecolor='purple'),
        plt.Line2D([0], [0], marker='o', color='w', label='High Risk', markersize=10, markerfacecolor='yellow'),
        plt.Line2D([0], [0], color='red', lw=2, label='Both Heart Disease'),
        plt.Line2D([0], [0], color='green', lw=2, label='Both Healthy'),
        plt.Line2D([0], [0], color='orange', lw=2, label='Mixed'),
    ]
    plt.legend(handles=legend_elements, loc='best')

    # Adding graph information
    num_nodes = G.number_of_nodes()
    num_edges = G.number_of_edges()
    plt.title('Heart Disease Analysis Network with Risk Scores\n'
              f'Number of nodes: {num_nodes}, Number of edges: {num_edges}')
    plt.xlabel('Nodes: blue - Healthy, purple - Heart Disease, yellow - High Risk\n'
               'Edges: red - Both Heart Disease, green - Both Healthy, orange - Mixed')

    plt.show()
    print("Graph displayed successfully!")
    end_time = time.time()
    print(f"Time taken to draw graph: {end_time - start_time:.2f} seconds")

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score

def train_and_predict_heart_disease(df, features, target, test_size=0.3, random_state=42):
    print("Splitting the data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(df[features], df[target], test_size=test_size, random_state=random_state)

    print("Training the decision tree model...")
    model = DecisionTreeClassifier(random_state=random_state)
    model.fit(X_train, y_train)

    print("Predicting heart disease for the test set...")
    y_pred = model.predict(X_test)

    print("Evaluating the model...")
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    class_report = classification_report(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("Classification Report:\n", class_report)
    print("Confusion Matrix:\n", conf_matrix)

    X_test['HeartDisease'] = y_pred
    X_train['HeartDisease'] = y_train

    metrics = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1 Score': f1,
        'Classification Report': class_report,
        'Confusion Matrix': str(conf_matrix)  # Convert the confusion matrix to a string
    }

    return pd.concat([X_train, X_test], axis=0), metrics


def export_analysis(df, G, metrics, centralities, risk_scores, high_risk_individuals, export_path='heart_disease_analysis.xlsx'):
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

    # Export risk scores
    risk_scores_df = pd.DataFrame.from_dict(risk_scores, orient='index', columns=['RiskScore'])
    risk_scores_df.reset_index(inplace=True)
    risk_scores_df.rename(columns={'index': 'ID'}, inplace=True)
    risk_scores_df.to_excel(writer, sheet_name='Risk Scores', index=False)

    # Export high-risk individuals
    high_risk_df = pd.DataFrame(high_risk_individuals, columns=['ID', 'RiskScore'])
    high_risk_df.to_excel(writer, sheet_name='High Risk Individuals', index=False)

    # Export model metrics
    metrics_df = pd.DataFrame.from_dict(metrics, orient='index', columns=['Value'])
    metrics_df.reset_index(inplace=True)
    metrics_df.rename(columns={'index': 'Metric'}, inplace=True)
    metrics_df.to_excel(writer, sheet_name='Model Metrics', index=False)

    # Close the Pandas Excel writer and output the Excel file.
    writer.close()
    print(f"Detailed analysis exported to {export_path} successfully!")

def main():
    file_path = 'heart_disease_data.csv'
    features = ['Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol', 'FastingBS', 'MaxHR', 'ExerciseAngina']
    target = 'HeartDisease'
    export_path = 'heart_disease_analysis.xlsx'

    df = load_dataset(file_path)
    data = normalize_data(df, features)

    # Step to calculate the graph and centrality measures before splitting the data
    threshold = np.percentile(np.linalg.norm(data[:, np.newaxis] - data, axis=2), 5)
    edges = calculate_edges(data, df, threshold)
    G = create_graph(df, edges)

    centralities = calculate_centrality_measures(G)
    df = integrate_centrality_measures(df, centralities)

    # Add centrality measures to features list
    centrality_features = ['closeness', 'betweenness', 'eigenvector', 'degree', 'modularity']
    features.extend(centrality_features)

    df_combined, metrics = train_and_predict_heart_disease(df, features, target)
    df_combined.reset_index(inplace=True)
    df_combined.rename(columns={'index': 'ID'}, inplace=True)

    print(f"Metrics: {metrics}")

    # Re-create the graph with the combined dataset
    edges = calculate_edges(data, df_combined, threshold)
    G = create_graph(df_combined, edges)

    centralities = calculate_centrality_measures(G)
    df_combined = integrate_centrality_measures(df_combined, centralities)

    risk_scores, high_risk_individuals = calculate_risk_score(G, risk_threshold=0.0)

    print("High-risk individuals (sorted by risk score):")
    for node, score in high_risk_individuals:
        print(f"ID: {node}, Risk Score: {score}")

    draw_graph_with_risk(G, risk_scores, high_risk_individuals)

    # Export analysis
    export_analysis(df_combined, G, metrics, centralities, risk_scores, high_risk_individuals, export_path)

if __name__ == '__main__':
    main()

