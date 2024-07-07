import matplotlib.pyplot as plt
import networkx as nx

def draw_graph(G, color_map, node_size, edge_colors, edge_thickness):
    print("Drawing the graph...")
    plt.figure(figsize=(15, 15))
    pos = nx.spring_layout(G)  # or another layout of your choice
    nx.draw_networkx_nodes(G, pos, node_color=color_map, node_size=node_size, alpha=0.7)
    nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=edge_thickness, alpha=0.5)
    
    print("Adding labels to nodes...")
    nx.draw_networkx_labels(G, pos, font_size=8)
    plt.title('Heart Disease Analysis Network')
    print("Displaying the graph...")
    plt.show()
    print("Graph displayed successfully!")
