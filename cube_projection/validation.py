from cube_projection.config import Config
import numpy as np


def is_valid_cube(points, tolerance=160):
    """
    Check if 8 2D points (in shape (8, 1, 2)) form the projection of a cube with a tolerance.

    Args:
        points (np.ndarray): A NumPy array of shape (8, 1, 2).
        tolerance (float): Allowed deviation for edge and diagonal comparisons.

    Returns:
        bool: True if the points form a projected cube within the tolerance, False otherwise.
    """
    # Validate input type and shape
    if not isinstance(points, np.ndarray):
        raise ValueError("Input must be a NumPy array.")
    if points.shape != (8, 1, 2):
        raise ValueError(
            f"Input shape must be (8, 1, 2). Received shape: {points.shape}")

    # Reshape points from (8, 1, 2) to (8, 2)
    points = points.reshape(8, 2)

    # Define the edges of the front and back faces and connecting edges
    edges = [
        (0, 1), (1, 3), (3, 2), (2, 0),  # Front face
        (4, 5), (5, 7), (7, 6), (6, 4),  # Back face
        (0, 4), (1, 5), (2, 6), (3, 7),  # Connecting edges
    ]

    # Calculate all edge lengths
    edge_lengths = []
    for edge in edges:
        start, end = edge
        d = np.linalg.norm(points[start] - points[end])  # Euclidean distance
        edge_lengths.append(d)

    # Group edges into categories: front, back, and connecting
    front_edges = edge_lengths[:4]
    back_edges = edge_lengths[4:8]
    connecting_edges = edge_lengths[8:]

    # Check if front and back face edges are consistent within tolerance
    if not (np.max(front_edges) - np.min(front_edges) <= tolerance):
        print(f"error 1 {np.max(front_edges) - np.min(front_edges) }")
        return False
    if not (np.max(back_edges) - np.min(back_edges) <= tolerance):
        print(
            f"error 2 {np.max(back_edges) - np.min(back_edges)}")
        return False

    # Check if connecting edges are consistent within tolerance
    if not (np.max(connecting_edges) - np.min(connecting_edges) <= tolerance):
        print(
            f"error 3 {np.max(connecting_edges) - np.min(connecting_edges) }")
        return False

    # Check if diagonals of front and back faces are consistent within tolerance
    front_diag_1 = np.linalg.norm(points[0] - points[3])
    front_diag_2 = np.linalg.norm(points[1] - points[2])
    back_diag_1 = np.linalg.norm(points[4] - points[7])
    back_diag_2 = np.linalg.norm(points[5] - points[6])

    if not abs(front_diag_1 - front_diag_2) <= tolerance:
        print(f"eror 4 {abs(front_diag_1 - front_diag_2)}")
        return False
    if not abs(back_diag_1 - back_diag_2) <= tolerance:
        print(f"error 5 {abs(back_diag_1 - back_diag_2) }")
        return False

    # Ensure that face diagonals follow the perspective geometry within tolerance
    front_edge_mean = np.mean(front_edges)
    back_edge_mean = np.mean(back_edges)
    # if not abs(front_diag_1 - front_edge_mean * np.sqrt(2)) <= tolerance:
    #     print(f"error 6 {abs(front_diag_1 - front_edge_mean * np.sqrt(2)) }")
    #     return False
    # if not abs(back_diag_1 - back_edge_mean * np.sqrt(2)) <= tolerance:
    #     print(f"error 7 {abs(back_diag_1 - back_edge_mean * np.sqrt(2))}")
    #     return False

    # Estimate the cube's edge length and volume
    estimated_edge_length = np.mean(front_edges + back_edges)
    estimated_volume = estimated_edge_length ** 3

    # Validate the estimated volume is within the acceptable range
    if not (Config.MIN_CUBE_SIDE_LENGTH**3 <= estimated_volume <= Config.MAX_CUBE_SIDE_LENGTH**3):
        print(f"error 8 {Config.MIN_CUBE_SIDE_LENGTH**3 }")
        print(f"error 8 {Config.MAX_CUBE_SIDE_LENGTH**3 }")
        print(f"error 8 {estimated_volume}")
        return False
    

    return True
