import numpy as np
import pandas as pd
from typing import Union

# Type alias accepted by every function in this module
ArrayLike = Union[np.ndarray, pd.DataFrame]

def _to_numpy(X: ArrayLike) -> np.ndarray:
    """
    Convert a pandas DataFrame or numpy ndarray to a numpy ndarray.
    Args:
        X (ArrayLike): Input data — either a pd.DataFrame or np.ndarray.
    Returns:
        numpy.ndarray: Data as a plain numpy array.
    """
    if isinstance(X, pd.DataFrame):
        return X.to_numpy()
    return np.asarray(X)

#
def compute_euclidean_distances(X: ArrayLike, query: np.ndarray) -> np.ndarray:
    """
    Compute the Euclidean distance from a query point to every point in X.
    Args:
        X (ArrayLike): Training data of shape (n_samples, n_features).
            Accepts both numpy.ndarray and pandas.DataFrame.
        query (numpy.ndarray): A single query point of shape (n_features,).
    Returns:
        numpy.ndarray: Array of distances of shape (n_samples,).
    """
    if isinstance(X, pd.DataFrame):
        X = X.to_numpy()
    # X = _to_numpy(X)
    distances = np.sqrt(np.sum((X - query) ** 2, axis=1))
    return distances

def get_k_nearest_neighbours(distances: np.ndarray, k: int) -> np.ndarray:
    """
    Return the indices of the k nearest neighbours given a distance array.
    Args:
        distances (numpy.ndarray): Array of distances of shape (n_samples,).
        k (int): Number of nearest neighbours to retrieve.
    Returns:
        numpy.ndarray: Indices of the k nearest neighbours, shape (k,).
    """
    sorted_indices = np.argsort(distances)
    return sorted_indices[:k]

def knn_predict(X_train: ArrayLike, y_train: Union[np.ndarray, pd.Series],
                X_test: ArrayLike, k: int) -> np.ndarray:
    """
    Predict class labels for test points using K-Nearest Neighbours (majority vote).
    Args:
        X_train (ArrayLike): Training feature matrix of shape (n_train, n_features).
            Accepts both numpy.ndarray and pandas.DataFrame.
        y_train (numpy.ndarray or pd.Series): Training labels of shape (n_train,).
        X_test (ArrayLike): Test feature matrix of shape (n_test, n_features).
            Accepts both numpy.ndarray and pandas.DataFrame.
        k (int): Number of nearest neighbours.
    Returns:
        numpy.ndarray: Predicted class labels of shape (n_test,).
    """
    X_train = _to_numpy(X_train)
    X_test  = _to_numpy(X_test)
    y_train = np.asarray(y_train)

    predictions = []
    for query in X_test:
        distances = compute_euclidean_distances(X_train, query)
        neighbour_indices = get_k_nearest_neighbours(distances, k)
        neighbour_labels = y_train[neighbour_indices]
        # Majority vote
        values, counts = np.unique(neighbour_labels, return_counts=True)
        predictions.append(values[np.argmax(counts)])
    return np.array(predictions)


def initialise_centroids(X: np.ndarray, k: int, random_state=None) -> np.ndarray:
    """
    Randomly select k data points from X as initial cluster centroids.
    Args:
        X (numpy.ndarray): Dataset of shape (n_samples, n_features).
        k (int): Number of clusters.
    Returns:
        numpy.ndarray: Initial centroids of shape (k, n_features).
    """
    rng = np.random.default_rng(random_state)
    indices = rng.choice(X.shape[0], size=k, replace=False)
    return X[indices].copy()

def assign_clusters(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """
    Assign each data point to the nearest centroid.
    Args:
        X (numpy.ndarray): Dataset of shape (n_samples, n_features).
        centroids (numpy.ndarray): Current centroids of shape (k, n_features).
    Returns:
        numpy.ndarray: Cluster label for each point, shape (n_samples,).
    """
    distances = np.array([np.sqrt(np.sum((X - c) ** 2, axis=1)) for c in centroids])
    return np.argmin(distances, axis=0)

def update_centroids(X: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    """
    Recompute cluster centroids as the mean of all assigned points.
    Args:
        X (numpy.ndarray): Dataset of shape (n_samples, n_features).
        labels (numpy.ndarray): Current cluster assignments of shape (n_samples,).
        k (int): Number of clusters.
    Returns:
        numpy.ndarray: Updated centroids of shape (k, n_features).
    """
    centroids = np.array([X[labels == j].mean(axis=0) for j in range(k)])
    return centroids

def kmeans(X: ArrayLike, k: int, random_state=None, max_iter: int = 300,
           tol: float = 1e-4) -> tuple:
    """
    Run K-Means clustering from scratch.
    Args:
        X (ArrayLike): Dataset of shape (n_samples, n_features).
            Accepts both numpy.ndarray and pandas.DataFrame.
        k (int): Number of clusters.
        max_iter (int): Maximum number of iterations (default 300).
        tol (float): Convergence threshold on centroid shift (default 1e-4).
    Returns:
        tuple: A tuple containing:
            - numpy.ndarray: Cluster labels of shape (n_samples,).
            - numpy.ndarray: Final centroids of shape (k, n_features).
            - float: Final inertia (sum of squared distances to nearest centroid).
    """
    X = _to_numpy(X)
    centroids = initialise_centroids(X, k,random_state)

    for _ in range(max_iter):
        labels = assign_clusters(X, centroids)
        new_centroids = update_centroids(X, labels, k)
        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        if shift < tol:
            break

    inertia = sum(
        np.sum((X[labels == j] - centroids[j]) ** 2)
        for j in range(k)
    )
    return labels, centroids, inertia

def get_pairwise_distances(X: ArrayLike) -> np.ndarray:
    """
    Compute the pairwise Euclidean distance matrix for dataset X.
    Args:
        X (ArrayLike): Dataset of shape (n_samples, n_features).
            Accepts both numpy.ndarray and pandas.DataFrame.
    Returns:
        numpy.ndarray: Pairwise distance matrix of shape (n_samples, n_samples).
    """
    X = _to_numpy(X)
    n = X.shape[0]
    differences = X[:, np.newaxis, :] - X[np.newaxis, :, :]
    distances = np.sqrt(np.sum(differences ** 2, axis=-1))
    return distances

def dbscan_optimised(X: ArrayLike, eps: float, min_pts: int) -> np.ndarray:
    """
    Run DBSCAN clustering using a precomputed distance matrix for efficiency.
    Args:
        X (ArrayLike): Dataset of shape (n_samples, n_features).
            Accepts both numpy.ndarray and pandas.DataFrame.
        eps (float): Neighbourhood radius.
        min_pts (int): Minimum number of points to form a core point.
    Returns:
        numpy.ndarray: Cluster label for each point; noise points are labelled -1.
    """
    X = _to_numpy(X)
    distances = get_pairwise_distances(X)
    n = X.shape[0]
    labels = np.full(n, -1, dtype=int)   # -1 = unvisited / noise
    cluster_id = 0
    for i in range(n):
        if labels[i] != -1:
            continue   # already processed
        neighbours_idx = np.where(distances[i] <= eps)[0].tolist()

        if len(neighbours_idx) < min_pts:
            labels[i] = -1   # noise
            continue
        # Start a new cluster
        labels[i] = cluster_id
        neighbours_queue = X[neighbours_idx].tolist()
        while neighbours_queue:
            q = neighbours_queue.pop(0)
            q_idx = np.where((X == q).all(axis=1))[0][0]
            if labels[q_idx] != -1:
                continue  # already in another cluster
            labels[q_idx] = cluster_id
            q_neighbours_idx = np.where(distances[q_idx] <= eps)[0].tolist()
            if len(q_neighbours_idx) >= min_pts:
                neighbours_queue.extend(X[q_neighbours_idx].tolist())
        cluster_id += 1
    return labels

def get_dbscan_neighbours(X: np.ndarray, point_idx: int, eps: float) -> list:
    """
    Find all points within epsilon distance of a given point.
    Args:
        X (numpy.ndarray): Dataset of shape (n_samples, n_features).
        point_idx (int): Index of the query point.
        eps (float): Neighbourhood radius epsilon.
    Returns:
        list: Indices of all points within eps of the query point (including itself).
    """
    distances = compute_euclidean_distances(X, X[point_idx])
    neighbours = np.where(distances <= eps)[0].tolist()
    return neighbours

def dbscan(X: ArrayLike, eps: float, min_pts: int) -> np.ndarray:
    """
    Run DBSCAN clustering from scratch.
    Args:
        X (ArrayLike): Dataset of shape (n_samples, n_features).
            Accepts both numpy.ndarray and pandas.DataFrame.
        eps (float): Neighbourhood radius.
        min_pts (int): Minimum number of points to form a core point.
    Returns:
        numpy.ndarray: Cluster label for each point; noise points are labelled -1.
    """
    X = _to_numpy(X)
    n = X.shape[0]
    labels = np.full(n, -1, dtype=int)   # -1 = unvisited / noise
    cluster_id = 0

    for i in range(n):
        if labels[i] != -1:
            continue   # already processed

        neighbours = get_dbscan_neighbours(X, i, eps)

        if len(neighbours) < min_pts:
            labels[i] = -1   # noise
            continue

        # Start a new cluster
        labels[i] = cluster_id
        seed_set = list(neighbours)
        seed_set.remove(i)

        while seed_set:
            q = seed_set.pop(0)
            if labels[q] == -1:
                labels[q] = cluster_id   # border → assign cluster
            if labels[q] != -1 and labels[q] != cluster_id:
                continue  # already in another cluster
            labels[q] = cluster_id
            q_neighbours = get_dbscan_neighbours(X, q, eps)
            if len(q_neighbours) >= min_pts:
                seed_set.extend(
                    [p for p in q_neighbours if labels[p] == -1])

        cluster_id += 1

    return labels

#
def initialise_membership_matrix(n_samples: int, n_clusters: int) -> np.ndarray:
    """
    Randomly initialise a fuzzy membership matrix where each row sums to 1.
    Args:
        n_samples (int): Number of data points.
        n_clusters (int): Number of clusters c.
    Returns:
        numpy.ndarray: Membership matrix U of shape (n_samples, n_clusters).
    """
    U = np.random.dirichlet(np.ones(n_clusters), size=n_samples)
    return U

def compute_fuzzy_centroids(X: np.ndarray, U: np.ndarray, m: float) -> np.ndarray:
    """
    Compute cluster centroids using fuzzy membership values.
    Args:
        X (numpy.ndarray): Dataset of shape (n_samples, n_features).
        U (numpy.ndarray): Membership matrix of shape (n_samples, n_clusters).
        m (float): Fuzziness exponent (typically m=2).
    Returns:
        numpy.ndarray: Centroids array of shape (n_clusters, n_features).
    """
    U_m = U ** m
    centroids = (U_m.T @ X) / U_m.sum(axis=0)[:, np.newaxis]
    return centroids

def update_membership_matrix(X: np.ndarray, centroids: np.ndarray, m: float) -> np.ndarray:
    """
    Update the fuzzy membership matrix based on current centroids.
    Args:
        X (numpy.ndarray): Dataset of shape (n_samples, n_features).
        centroids (numpy.ndarray): Current centroids of shape (n_clusters, n_features).
        m (float): Fuzziness exponent.
    Returns:
        numpy.ndarray: Updated membership matrix of shape (n_samples, n_clusters).
    """
    n_samples = X.shape[0]
    n_clusters = centroids.shape[0]
    U = np.zeros((n_samples, n_clusters))
    exponent = 2 / (m - 1)

    for i in range(n_samples):
        dists = np.array([np.linalg.norm(X[i] - centroids[j]) for j in range(n_clusters)])
        for j in range(n_clusters):
            if dists[j] == 0:
                U[i, j] = 1.0
            else:
                U[i, j] = 1.0 / np.sum((dists[j] / dists) ** exponent)
    return U

def fuzzy_cmeans(X: ArrayLike, n_clusters: int, m: float = 2.0,
                 max_iter: int = 150, tol: float = 1e-4) -> tuple:
    """
    Run Fuzzy C-Means clustering from scratch.
    Args:
        X (ArrayLike): Dataset of shape (n_samples, n_features).
            Accepts both numpy.ndarray and pandas.DataFrame.
        n_clusters (int): Number of clusters c.
        m (float): Fuzziness exponent (default 2.0).
        max_iter (int): Maximum number of iterations.
        tol (float): Convergence threshold on membership matrix change.
    Returns:
        tuple: A tuple containing:
            - numpy.ndarray: Final membership matrix U of shape (n_samples, n_clusters).
            - numpy.ndarray: Final cluster centroids of shape (n_clusters, n_features).
            - numpy.ndarray: Hard cluster labels derived from max membership, shape (n_samples,).
    """
    X = _to_numpy(X)
    U = initialise_membership_matrix(X.shape[0], n_clusters)

    for _ in range(max_iter):
        U_prev = U.copy()
        centroids = compute_fuzzy_centroids(X, U, m)
        U = update_membership_matrix(X, centroids, m)
        if np.linalg.norm(U - U_prev) < tol:
            break

    hard_labels = np.argmax(U, axis=1)
    return U, centroids, hard_labels
