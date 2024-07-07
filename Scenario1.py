import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from itertools import combinations
from sklearn.preprocessing import MinMaxScaler
import pickle
import time

def load_dataset(file_path, cache_path='cached_dataset.pkl'):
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
    return df

def normalize_data(df, features, cache_path='cached_normalized_data.pkl'):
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
    return data

def euclidean_distance(a, b):
    return np.linalg.norm(a - b)

def calculate_edges(data, patient_ids, threshold, cache_path='cached_edges.pkl'):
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
                edges.append((patient_ids[i], patient_ids[j], distance))
            count += 1
            if count % 1000 == 0:
                print(f"Processed {count}/{total_combinations} edge combinations...")
        
        with open(cache_path, 'wb') as f:
            pickle.dump(edges, f)
        print("Edges calculated and cached successfully!")
    return edges

def create_graph(df, edges):
    print("Creating graph...")
    G = nx.Graph()
    
    print("Adding nodes...")
    for index, row in df.iterrows():
        G.add_node(row['ID'], Age=row['Age'], Sex=row['Sex'], ChestPainType=row['ChestPainType'],
                   RestingBP=row['RestingBP'], Cholesterol=row['Cholesterol'], FastingBS=row['FastingBS'],
                   MaxHR=row['MaxHR'], ExerciseAngina=row['ExerciseAngina'], HeartDisease=row['HeartDisease'])
    print("Nodes added successfully!")
    
    print("Adding edges...")
    for edge in edges:
        G.add_edge(edge[0], edge[1], weight=edge[2])
    print("Edges added successfully!")
    
    return G

def set_edge_properties(G):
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
    return edge_colors, edge_thickness

def calculate_centrality_measures(G, cache_path='cached_centralities.pkl'):
    try:
        print("Loading cached centrality measures...")
        with open(cache_path, 'rb') as f:
            centralities = pickle.load(f)
        print("Cached centrality measures loaded successfully!")
    except FileNotFoundError:
        print("Cached centrality measures not found. Calculating centrality measures...")
        centralities = {}
        start_time = time.time()

        print("Calculating closeness centrality...")
        centralities['closeness'] = nx.closeness_centrality(G)
        print(f"Closeness centrality calculated in {time.time() - start_time:.2f} seconds.")

        start_time = time.time()
        print("Calculating betweenness centrality...")
        centralities['betweenness'] = nx.betweenness_centrality(G)
        print(f"Betweenness centrality calculated in {time.time() - start_time:.2f} seconds.")

        start_time = time.time()
        print("Calculating eigenvector centrality...")
        centralities['eigenvector'] = nx.eigenvector_centrality(G)
        print(f"Eigenvector centrality calculated in {time.time() - start_time:.2f} seconds.")

        with open(cache_path, 'wb') as f:
            pickle.dump(centralities, f)
        print("Centrality measures calculated and cached successfully!")

    return centralities

def calculate_risk_score(G, centralities, risk_threshold=0.1):
    risk_scores = {}
    closeness_centrality = centralities['closeness']
    betweenness_centrality = centralities['betweenness']
    eigenvector_centrality = centralities['eigenvector']

    print("Calculating risk scores...")
    for node in G.nodes:
        if G.nodes[node]['HeartDisease'] == 0:  # Only consider healthy individuals
            neighbors = list(G.neighbors(node))
            if not neighbors:
                continue

            similarity_scores = []
            for neighbor in neighbors:
                if G.nodes[neighbor]['HeartDisease'] == 1:  # Only consider sick neighbors
                    similarity = 1 / (1 + euclidean_distance(
                        np.array([G.nodes[node][feat] for feat in ['Age', 'RestingBP', 'Cholesterol', 'MaxHR']]),
                        np.array([G.nodes[neighbor][feat] for feat in ['Age', 'RestingBP', 'Cholesterol', 'MaxHR']])
                    ))
                    similarity_scores.append(similarity)

            if similarity_scores:
                avg_similarity = np.mean(similarity_scores)
                risk_scores[node] = (closeness_centrality[node] + betweenness_centrality[node] + eigenvector_centrality[node]) * avg_similarity
                print(f"Calculated risk score for node {node}: {risk_scores[node]}")

    print("Risk scores calculated successfully!")

    high_risk_individuals = {node: score for node, score in risk_scores.items() if score <= risk_threshold}
    high_risk_individuals_sorted = sorted(high_risk_individuals.items(), key=lambda item: item[1], reverse=True)

    return risk_scores, high_risk_individuals_sorted

def draw_graph_with_risk(G, risk_scores, high_risk_individuals):
    print("Drawing the graph with risk scores...")
    plt.figure(figsize=(15, 15))
    pos = nx.spring_layout(G)  # or another layout of your choice

    color_map = []
    for node in G.nodes:
        if G.nodes[node]['HeartDisease'] == 1:
            color_map.append('red')
        elif node in [item[0] for item in high_risk_individuals]:
            color_map.append('yellow')  # Highlight high-risk healthy individuals
        else:
            color_map.append('blue')

    node_size = [G.nodes[node]['RestingBP'] for node in G.nodes]  # Adjust scaling as necessary

    edge_colors, edge_thickness = set_edge_properties(G)

    nx.draw_networkx_nodes(G, pos, node_color=color_map, node_size=node_size, alpha=0.7)
    nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=edge_thickness, alpha=0.5)

    nx.draw_networkx_labels(G, pos, font_size=8)
    plt.title('Heart Disease Analysis Network with Risk Scores')
    plt.show()
    print("Graph displayed successfully!")

def main():
    file_path = 'heart_disease_data.csv'
    features = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR']

    df = load_dataset(file_path)
    data = normalize_data(df, features)

    patient_ids = df['ID'].values
    threshold = np.percentile(np.linalg.norm(data[:, np.newaxis] - data, axis=2), 5)
    edges = calculate_edges(data, patient_ids, threshold)

    G = create_graph(df, edges)

    centralities = calculate_centrality_measures(G)
    
    risk_threshold = 0.005  # Adjust the threshold value as necessary
    risk_scores, high_risk_individuals = calculate_risk_score(G, centralities, risk_threshold=risk_threshold)

    print("High-risk individuals (sorted by risk score):")
    for node, score in high_risk_individuals:
        print(f"ID: {node}, Risk Score: {score}")

    draw_graph_with_risk(G, risk_scores, high_risk_individuals)

if __name__ == "__main__":
    main()
