import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from itertools import combinations
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import pickle
import time
import random

def load_dataset(file_path, cache_path='cached_dataset_test.pkl'):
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

def normalize_data(df, features, cache_path='cached_normalized_data_test.pkl'):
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

def calculate_edges(data, df, threshold, cache_path='cached_edges_test.pkl'):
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

def calculate_centrality_measures(G, cache_path='cached_centralities_test.pkl'):
    try:
        print("Loading cached centrality measures...")
        with open(cache_path, 'rb') as f:
            centralities = pickle.load(f)
        print("Cached centrality measures loaded successfully!")
    except FileNotFoundError:
        print("Cached centrality measures not found. Calculating centrality measures...")
        centralities = {}
        start_time = time.time()

        healthy_nodes = [n for n, d in G.nodes(data=True) if d['HeartDisease'] == 0]
        sick_nodes = [n for n, d in G.nodes(data=True) if d['HeartDisease'] == 1]

        # Initialize centrality dictionaries for sick nodes
        centralities['closeness'] = {node: 0 for node in healthy_nodes}
        centralities['betweenness'] = {node: 0 for node in healthy_nodes}
        centralities['eigenvector'] = {node: 0 for node in healthy_nodes}

        print("Calculating centrality measures for each healthy node...")
        for node in healthy_nodes:
            subgraph_nodes = sick_nodes + [node]
            subgraph = G.subgraph(subgraph_nodes)

            if len(subgraph) < 2:
                print(f"Skipping centrality calculation for node {node} due to insufficient subgraph size.")
                continue

            if not nx.is_connected(subgraph):
                print(f"Skipping centrality calculation for node {node} due to disconnected subgraph.")
                continue

            try:
                print(f"Calculating closeness centrality for node {node}...")
                closeness = nx.closeness_centrality(subgraph)
                centralities['closeness'][node] = closeness[node]

                print(f"Calculating betweenness centrality for node {node}...")
                betweenness = nx.betweenness_centrality(subgraph)
                centralities['betweenness'][node] = betweenness[node]

                print(f"Calculating eigenvector centrality for node {node}...")
                eigenvector = nx.eigenvector_centrality(subgraph, max_iter=1000)
                centralities['eigenvector'][node] = eigenvector[node]

            except Exception as e:
                print(f"Error calculating centrality measures for node {node}: {e}")

        with open(cache_path, 'wb') as f:
            pickle.dump(centralities, f)
        print("Centrality measures calculated and cached successfully!")

    return centralities


def calculate_risk_score(G, risk_threshold=0.1):
    start_time = time.time()
    risk_scores = {}
    # closeness_centrality = centralities['closeness']
    # betweenness_centrality = centralities['betweenness']
    # eigenvector_centrality = centralities['eigenvector']

    print("Calculating risk scores...")
    for node in G.nodes:
        print("node: {}".format(node))
        if G.nodes[node]['HeartDisease'] == 0:  # Only consider healthy individuals
            neighbors = list(G.neighbors(node))
            if not neighbors:
                continue

            similarity_scores = []
            healthy_count = 0
            sick_count = 0
            for neighbor in neighbors:
                # print("node",G.nodes[neighbor])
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
                    # print("weight",weight)
                    # risk_scores[node] = (closeness_centrality[node] + betweenness_centrality[node] + eigenvector_centrality[node]) * avg_similarity * weight
                    risk_scores[node] = avg_similarity * weight
                    print(f"Calculated risk score for node {node}: {risk_scores[node]}")

    print("Risk scores calculated successfully!")
    end_time = time.time()
    print(f"Time taken to calculate risk scores: {end_time - start_time:.2f} seconds")

    high_risk_individuals = {node: score for node, score in risk_scores.items() if score <= risk_threshold}
    high_risk_individuals_sorted = sorted(high_risk_individuals.items(), key=lambda item: item[1], reverse=True)

    return risk_scores, high_risk_individuals_sorted

def draw_graph_with_risk(G, risk_scores, high_risk_individuals, pos_cache_path='cached_positions_test.pkl'):
    start_time = time.time()
    print("Drawing the graph with risk scores...")
    plt.figure(figsize=(15, 15))

    try:
        print("Loading cached node positions...")
        with open(pos_cache_path, 'rb') as f:
            pos = pickle.load(f)
        print("Cached node positions loaded successfully!")
    except FileNotFoundError:
        print("Cached node positions not found. Generating new positions...")
        pos = nx.spring_layout(G)  # or another layout of your choice
        with open(pos_cache_path, 'wb') as f:
            pickle.dump(pos, f)
        print("Node positions generated and cached successfully!")

    color_map = []
    for node in G.nodes:
        if G.nodes[node]['HeartDisease'] == 1:
            color_map.append('purple')
        elif node in [item[0] for item in high_risk_individuals]:
            color_map.append('yellow')  # Highlight high-risk healthy individuals
        else:
            color_map.append('blue')

    node_size = [G.nodes[node]['RestingBP'] for node in G.nodes]  # Adjust scaling as necessary

    edge_colors, edge_thickness = set_edge_properties(G)

    nx.draw_networkx_nodes(G, pos, node_color=color_map, node_size=node_size, alpha=0.7)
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


def split_data(df):
    healthy = df[df['HeartDisease'] == 0]
    diseased = df[df['HeartDisease'] == 1]
    
    healthy_train, healthy_test = train_test_split(healthy, test_size=0.3, random_state=42)
    diseased_train, diseased_test = train_test_split(diseased, test_size=0.3, random_state=42)
    
    train = pd.concat([healthy_train, diseased_train])
    test = pd.concat([healthy_test, diseased_test])
    
    return train, test

def change_labels(test, change_ratio=0.3):
    diseased_test = test[test['HeartDisease'] == 1]
    change_count = int(len(diseased_test) * change_ratio)
    changed_nodes = diseased_test.sample(n=change_count, random_state=42)
    
    test.loc[changed_nodes.index, 'HeartDisease'] = 0
    return test, changed_nodes

def export_changed_nodes(changed_nodes, filename='changed_nodes.csv'):
    changed_nodes.to_csv(filename, index=False)
    print(f"Exported changed nodes to {filename}")

def main():
    file_path = 'heart_disease_data.csv'
    features = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR']

    df = load_dataset(file_path)
    train, test = split_data(df)

    data = normalize_data(train, features)

    threshold = np.percentile(np.linalg.norm(data[:, np.newaxis] - data, axis=2), 5)
    edges = calculate_edges(data, train, threshold)

    
    test, changed_nodes = change_labels(test)
    export_changed_nodes(changed_nodes)

    G = create_graph(test, edges) 

    risk_threshold = 0.000000000  # Adjust the threshold value as necessary
    risk_scores, high_risk_individuals = calculate_risk_score(G, risk_threshold=risk_threshold)

    print("High-risk individuals (sorted by risk score):")
    for node, score in high_risk_individuals:
        print(f"ID: {node}, Risk Score: {score}")

    high_risk_changed_nodes = [node for node in high_risk_individuals if node[0] in changed_nodes['ID'].values]

    draw_graph_with_risk(G, risk_scores, high_risk_changed_nodes)

if __name__ == "__main__":
    main()
