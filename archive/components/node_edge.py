def set_node_properties(G):
    print("Setting node colors...")
    color_map = ['red' if G.nodes[node]['HeartDisease'] == 1 else 'blue' for node in G.nodes]
    print("Node colors set successfully!")
    
    print("Setting node sizes...")
    node_size = [G.nodes[node]['RestingBP'] * 10 for node in G.nodes]
    print("Node sizes set successfully!")
    
    return color_map, node_size

def set_edge_properties(G):
    print("Setting edge colors...")
    edge_colors = []
    for u, v, data in G.edges(data=True):
        if G.nodes[u]['HeartDisease'] == 1 and G.nodes[v]['HeartDisease'] == 1:
            edge_colors.append('red')
        elif G.nodes[u]['HeartDisease'] == 0 and G.nodes[v]['HeartDisease'] == 0:
            edge_colors.append('green')
        else:
            edge_colors.append('orange')
    print("Edge colors set successfully!")
    
    print("Setting edge thicknesses...")
    edge_thickness = []
    for u, v, data in G.edges(data=True):
        if G.nodes[u]['ChestPainType'] == G.nodes[v]['ChestPainType']:
            edge_thickness.append(2)  # Thicker line for similar ChestPainType
        else:
            edge_thickness.append(0.5)  # Thinner line for different ChestPainType
    print("Edge thicknesses set successfully!")
    
    return edge_colors, edge_thickness
