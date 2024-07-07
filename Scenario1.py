# Import necessary libraries
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from itertools import combinations
from sklearn.preprocessing import MinMaxScaler

# Function to load dataset
def load_dataset(file_path):
    print("Loading dataset...")
    df = pd.read_csv(file_path)
    print("Dataset loaded successfully!")
    return df

# Function to normalize data
def normalize_data(df, features):
    print("Normalizing data...")
    scaler = MinMaxScaler()
    data = scaler.fit_transform(df[features])
    print("Data normalization complete!")
    return data

# Function to calculate Euclidean distance
def euclidean_distance(a, b):
    return np.linalg.norm(a - b)

# Function to calculate pairwise distances and apply threshold
def calculate_edges(data, patient_ids, threshold):
    print("Calculating pairwise Euclidean distances...")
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
    print("Nodes added successfully!")
    
    print("Adding edges...")
    for edge in edges:
        G.add_edge(edge[0], edge[1], weight=edge[2])
    print("Edges added successfully!")
    
    return G

# Function to set node properties
def set_node_properties(G):
    print("Setting node colors...")
    color_map = ['red' if G.nodes[node]['HeartDisease'] == 1 else 'blue' for node in G.nodes]
    print("Node colors set successfully!")
    
    print("Setting node sizes...")
    node_size = [G.nodes[node]['RestingBP'] / 2 for node in G.nodes]  # Adjust scaling as necessary
    print("Node sizes set successfully!")
    
    return color_map, node_size

# Function to set edge properties
def set_edge_properties(G):
    print("Setting edge colors...")
    edge_colors = []
    for u, v in G.edges():
        if G.nodes[u]['HeartDisease'] == 1 and G.nodes[v]['HeartDisease'] == 1:
            edge_colors.append('red')
        elif G.nodes[u]['HeartDisease'] == 0 and G.nodes[v]['HeartDisease'] == 0:
            edge_colors.append('green')
        else:
            edge_colors.append('orange')
    print("Edge colors set successfully!")
    
    print("Setting edge thicknesses...")
    edge_thickness = []
    for u, v in G.edges():
        if G.nodes[u]['ChestPainType'] == G.nodes[v]['ChestPainType']:
            edge_thickness.append(3)  # Thicker line for similar ChestPainType
        else:
            edge_thickness.append(1)  # Thinner line for different ChestPainType
    print("Edge thicknesses set successfully!")
    
    return edge_colors, edge_thickness

# Function to draw graph
def draw_graph(G, color_map, node_size, edge_colors, edge_thickness, show_labels=False):
    print("Drawing the graph...")
    plt.figure(figsize=(20, 20))  # Increased figure size
    pos = nx.spring_layout(G, seed=42)  # or another layout of your choice
    nx.draw_networkx_nodes(G, pos, node_color=color_map, node_size=node_size, alpha=0.7)
    nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=edge_thickness, alpha=0.5)
    
    if show_labels:
        print("Adding labels to nodes...")
        nx.draw_networkx_labels(G, pos, font_size=8)
    
    plt.title('Heart Disease Analysis Network')
    plt.axis('off')  # Turn off axis for better visualization
    print("Displaying the graph...")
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
    
    # Set properties
    color_map, node_size = set_node_properties(G)
    edge_colors, edge_thickness = set_edge_properties(G)
    
    # Draw graph
    draw_graph(G, color_map, node_size, edge_colors, edge_thickness, show_labels=False)

if __name__ == "__main__":
    main()
