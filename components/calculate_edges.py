import numpy as np
from itertools import combinations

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
