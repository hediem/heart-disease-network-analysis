# Import necessary libraries
import pickle
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from itertools import combinations
from sklearn.preprocessing import MinMaxScaler
import time

# Function to load dataset
def load_dataset(file_path, cache_path='cached_dataset.pkl'):
    try:
        print("Loading cached dataset...")
        df = pd.read_pickle(cache_path)
        print("Cached dataset loaded successfully!")
    except FileNotFoundError:
        print("Cached dataset not found. Loading dataset from CSV...")
        df = pd.read_csv(file_path)
        df.to_pickle(cache_path)
        print(f"Dataset loaded and cached successfully! Number of records: {len(df)}")
    return df

# Function to normalize data
def normalize_data(df, features, cache_path='cached_normalized_data.npy'):
    try:
        print("Loading cached normalized data...")
        data = np.load(cache_path)
        print("Cached normalized data loaded successfully!")
    except FileNotFoundError:
        print("Cached normalized data not found. Normalizing data...")
        scaler = MinMaxScaler()
        data = scaler.fit_transform(df[features])
        np.save(cache_path, data)
        print("Data normalization complete and cached successfully!")
    return data


# Function to calculate Euclidean distance
def euclidean_distance(a, b):
    return np.linalg.norm(a - b)

# Function to calculate pairwise distances and apply threshold
def calculate_edges(data, patient_ids, threshold, cache_path='cached_edges.pkl'):
    try:
        print("Loading cached edges...")
        with open(cache_path, 'rb') as f:
            edges = pickle.load(f)
        print(f"Cached edges loaded successfully! Total edges: {len(edges)}")
    except FileNotFoundError:
        print("Cached edges not found. Calculating pairwise Euclidean distances...")
        distances = np.linalg.norm(data[:, np.newaxis] - data, axis=2)
        pairs = list(combinations(range(len(data)), 2))
        
        print(f"Threshold (5th percentile): {threshold}")
        
        edges = []
        count = 0
        added_edges = 0
        for (i, j) in pairs:
            distance = distances[i, j]
            if distance < threshold:
                edges.append((patient_ids[i], patient_ids[j], distance))
                added_edges += 1
            count += 1
            if count % 1000 == 0:
                print(f"Processed {count}/{len(pairs)} edge combinations... Added {added_edges} edges.")
        with open(cache_path, 'wb') as f:
            pickle.dump(edges, f)
        print(f"Total edges added: {added_edges} and cached successfully!")
    return edges


# Function to create and populate graph
def create_graph(df, edges):
    print("Creating graph...")
    G = nx.Graph()
    
    print("Adding nodes...")
    for index, row in df.iterrows():
        G.add_node(row['ID'], Age=row['Age'], Sex=row['Sex'], ChestPainType=row['ChestPainType'],
                   RestingBP=row['RestingBP'], Cholesterol=row['Cholesterol'], FastingBS=row['FastingBS'],
                   MaxHR=row['MaxHR'], ExerciseAngina=row['ExerciseAngina'], HeartDisease=row['HeartDisease'])
    print(f"Nodes added successfully! Total nodes: {G.number_of_nodes()}")
    
    print("Adding edges...")
    for edge in edges:
        G.add_edge(edge[0], edge[1], weight=edge[2])
    print(f"Edges added successfully! Total edges: {G.number_of_edges()}")
    
    return G

# Function to calculate risk score
def calculate_risk_score(G, cache_path='cached_centralities.pkl'):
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
    
    risk_scores = {}
    closeness_centrality = centralities['closeness']
    betweenness_centrality = centralities['betweenness']
    eigenvector_centrality = centralities['eigenvector']
    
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
    return risk_scores


# Function to draw graph with risk scores
def draw_graph_with_risk(G, risk_scores):
    print("Drawing the graph with risk scores...")
    pos = nx.spring_layout(G, seed=42)
    
    # Node colors
    color_map = ['red' if G.nodes[node]['HeartDisease'] == 1 else 'blue' for node in G.nodes]
    
    # Node sizes
    node_size = [G.nodes[node]['RestingBP'] * 1.5 for node in G.nodes]  # Adjust scaling as necessary
    
    # Edge colors
    edge_colors = []
    for u, v in G.edges():
        if G.nodes[u]['HeartDisease'] == 1 and G.nodes[v]['HeartDisease'] == 1:
            edge_colors.append('red')
        elif G.nodes[u]['HeartDisease'] == 0 and G.nodes[v]['HeartDisease'] == 0:
            edge_colors.append('green')
        else:
            edge_colors.append('orange')
    
    # Edge thicknesses
    edge_thickness = []
    for u, v in G.edges():
        if G.nodes[u]['ChestPainType'] == G.nodes[v]['ChestPainType']:
            edge_thickness.append(2)
        else:
            edge_thickness.append(0.5)
    
    plt.figure(figsize=(15, 15))
    nx.draw_networkx_nodes(G, pos, node_color=color_map, node_size=node_size, alpha=0.7)
    nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=edge_thickness, alpha=0.5)
    
    # Add labels
    for node in G.nodes:
        if node in risk_scores:
            nx.draw_networkx_labels(G, pos, labels={node: f"{node}\n{risk_scores[node]:.2f}"}, font_size=8, font_color='black')
    
    plt.title('Heart Disease Analysis Network with Risk Scores')
    plt.axis('off')
    plt.show()
    print("Graph displayed successfully!")

# Main function to tie everything together
def main():
    file_path = 'heart_disease_data.csv'
    features = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR']
    
    # Load and normalize dataset
    df = load_dataset(file_path)
    data = normalize_data(df, features)
    
    # Calculate pairwise distances and apply threshold
    patient_ids = df['ID'].values
    threshold = np.percentile(np.linalg.norm(data[:, np.newaxis] - data, axis=2), 5)
    edges = calculate_edges(data, patient_ids, threshold)
    
    # Create and populate graph
    G = create_graph(df, edges)
    
    # Calculate risk scores
    risk_scores = calculate_risk_score(G)
    
    # Draw graph with risk scores
    draw_graph_with_risk(G, risk_scores)

if __name__ == "__main__":
    main()

