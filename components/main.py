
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
    draw_graph(G, color_map, node_size, edge_colors, edge_thickness)

if __name__ == "__main__":
    main()
