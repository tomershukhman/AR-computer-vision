import numpy as np

# Function to check if four points form a rectangle
def is_rectangle(points, min_edge_length=100, tolerance=1000):
    if len(points) != 4:
        print("From is_rectangle: No 4 edges..")
        return False

    # Calculate distances between consecutive points
    edges = [
        np.linalg.norm(points[0] - points[1]),
        np.linalg.norm(points[1] - points[2]),
        np.linalg.norm(points[2] - points[3]),
        np.linalg.norm(points[3] - points[0])
    ]

    # Calculate diagonals
    diagonals = [
        np.linalg.norm(points[0] - points[2]),
        np.linalg.norm(points[1] - points[3])
    ]

    # Check if edges are above the minimum length
    if any(edge < min_edge_length for edge in edges):
        print(f"From is_rectangle: Found too short edge {min(edges)}")
        return False

    # Check if opposite edges and diagonals are roughly equal
    ands = []
    ands.append({"condition": np.isclose(edges[0], edges[2], atol=tolerance), "edges": [edges[0], edges[2]]})
    ands.append({"condition": np.isclose(edges[1], edges[3], atol=tolerance), "edges": [edges[1], edges[3]]})
    ands.append({"condition": np.isclose(diagonals[0], diagonals[1], atol=tolerance), "edges": [diagonals[0], diagonals[1]]})

    for item in ands:
        if not item["condition"]:
            print(f"From is_rectangle: Not roughly equal: {item['edges']}")
                      
    return (np.isclose(edges[0], edges[2], atol=tolerance) and
            np.isclose(edges[1], edges[3], atol=tolerance) and
            np.isclose(diagonals[0], diagonals[1], atol=tolerance))