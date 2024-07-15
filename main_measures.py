import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from itertools import combinations
from sklearn.preprocessing import MinMaxScaler
import pickle
import time
from networkx.algorithms.community import modularity, greedy_modularity_communities

def load_dataset(file_path, cache_path='cached_dataset_measures_total.pkl'):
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

def normalize_data(df, features, cache_path='cached_normalized_data_measures_total.pkl'):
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

def calculate_edges(data, df, threshold, cache_path='cached_edges_measures_total.pkl'):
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
                edges.append((df.iloc[i]['ID'], df.iloc[j]['ID'], distance))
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
                   MaxHR=row['MaxHR'], ExerciseAngina=row['ExerciseAngina'], HeartDisease=row['HeartDisease'])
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

def calculate_centrality_measures(G, cache_path='cached_centralities_measures_total.pkl'):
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

def save_to_excel(df, centralities, file_path='heart_disease_centralities_total.xlsx'):
    print("Saving data to Excel...")
    for measure, values in centralities.items():
        df[measure] = df['ID'].map(values)

    df.to_excel(file_path, index=False)
    print(f"Data saved to {file_path} successfully!")

def main():
    file_path = 'heart_disease_data.csv'
    features = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR']

    df = load_dataset(file_path)
    data = normalize_data(df, features)

    patient_ids = df['ID'].values
    threshold = np.percentile(np.linalg.norm(data[:, np.newaxis] - data, axis=2), 5)
    edges = calculate_edges(data, df, threshold)

    G = create_graph(df, edges)
    centralities = calculate_centrality_measures(G)
    save_to_excel(df, centralities)

    # risk_threshold = 0.000000000  # Adjust the threshold value as necessary
    # risk_scores, high_risk_individuals = calculate_risk_score(G, centralities, risk_threshold=risk_threshold)
    # risk_scores, high_risk_individuals = calculate_risk_score(G, risk_threshold=risk_threshold)

    # print("High-risk individuals (sorted by risk score):")
    # for node, score in high_risk_individuals:
    #     print(f"ID: {node}, Risk Score: {score}")

    # draw_graph_with_risk(G, risk_scores, high_risk_individuals)

if __name__ == "__main__":
    main()
