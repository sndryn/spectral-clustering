import math

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sklearn.cluster import KMeans


class SpectralClustering:
    """Spectral clustering for weighted graphs (Ng, Jordan & Weiss, 2001).

    Groups the nodes of an undirected weighted graph into k clusters by
    embedding them with the top-k eigenvectors of the normalized affinity
    matrix and running k-means on the row-normalized embedding.

    Parameters
    ----------
    k : int or None, default=None
        Number  of clusters. If None, k is estimated from the eigenvalues
        of L with the eigengap heuristic.
    """

    def __init__(self, k=None):
        self.k = k

    def create_affinity_matrix(self, edges, n):
        """Build the symmetric affinity matrix A from an edge list (step 1).

        Parameters
        ----------
        edges : dict[tuple[int, int], float]
            Mapping from an edge (u, v) to its weight. Nodes are indexed
            from 0 to n - 1. Each edge is stored in both directions.
        n : int
            Number of nodes.

        Returns
        -------
        np.ndarray of shape (n, n)
            Affinity matrix with A[u, v] = A[v, u] = weight and zeros
            on the diagonal and for missing edges.
        """
        A = np.zeros((n, n), dtype=float)
        for edge, weight in edges.items():
            u, v = edge
            A[u, v] = weight
            A[v, u] = weight

        return A

    def create_inverse_squared_diagonal_matrix(self, A, n):
        """Build D^(-1/2), the inverse square root of the degree matrix (step 2).

        The degree of node i is the sum of row i of A. Every node must have
        at least one edge, otherwise its degree is 0 and the division fails.

        Parameters
        ----------
        A : np.ndarray of shape (n, n)
            Affinity matrix.
        n : int
            Number of nodes.

        Returns
        -------
        np.ndarray of shape (n, n)
            Diagonal matrix with 1 / sqrt(degree_i) on the diagonal.
        """
        D_inverse_squared = np.zeros((n, n), dtype=float)
        for i in range(n):
            sum_row = np.sum(A[i])
            D_inverse_squared[i, i] = 1 / np.sqrt(sum_row)
        return D_inverse_squared

    def create_laplacian_matrix(self, A, D_inverse_squared):
        """Compute L = D^(-1/2) A D^(-1/2) (step 2).

        This is the matrix the paper uses. The normalized graph Laplacian
        I - L has the same eigenvectors, with eigenvalues 1 - lambda.

        Parameters
        ----------
        A : np.ndarray of shape (n, n)
            Affinity matrix.
        D_inverse_squared : np.ndarray of shape (n, n)
            Diagonal matrix D^(-1/2).

        Returns
        -------
        np.ndarray of shape (n, n)
            Symmetric normalized affinity matrix L.
        """
        L = np.dot(np.dot(D_inverse_squared, A), D_inverse_squared)
        return L

    def create_matrix_from_eigenvectors(self, L):
        """Stack the k largest eigenvectors of L as columns of X (step 3).

        Uses np.linalg.eigh because L is symmetric; it returns eigenvalues
        in ascending order, so the last k columns are the largest. If k is
        None, it is first estimated with `generate_optimal_k`.

        Parameters
        ----------
        L : np.ndarray of shape (n, n)
            Symmetric normalized affinity matrix.

        Returns
        -------
        X : np.ndarray of shape (n, k)
            Matrix whose row i is the new k-dimensional
            representation of node i.
        eigenvalues : np.ndarray of shape (n,)
            All eigenvalues of L, in ascending order.
        """
        eigenvalues, eigenvectors = np.linalg.eigh(L)
        if self.k is None:
            self.k = self.generate_optimal_k(eigenvalues)

        X = eigenvectors[:, -self.k :]
        return X, eigenvalues

    def renormalize_matrix_from_eigenvectors(self, X):
        """Normalize each row of X to unit length (step 4).

        Y_ij = X_ij / sqrt(sum_j X_ij^2), so every row of Y lies on the
        surface of the unit sphere in k dimensions.

        Parameters
        ----------
        X : np.ndarray of shape (n, k)
            Matrix of the k largest eigenvectors.

        Returns
        -------
        np.ndarray of shape (n, k)
            Row-normalized matrix Y.
        """
        denom = np.sqrt((X**2).sum(axis=1, keepdims=True))
        denom[denom == 0] = 1
        Y = X / denom
        return Y

    def generate_optimal_k(self, eigenvalues):
        """Estimate the number of clusters k with the eigengap heuristic.

        The eigenvalues of L are converted to eigenvalues of the normalized
        Laplacian I - L (1 - lambda) and sorted in ascending order. k is the
        number of eigenvalues before the largest gap between two
        consecutive values.

        Based on:
        https://medium.com/data-science/spectral-graph-clustering-and-optimal-number-of-clusters-estimation-32704189afbe

        Parameters
        ----------
        eigenvalues : np.ndarray of shape (n,)
            Eigenvalues of L, in any order.

        Returns
        -------
        int
            Estimated number of clusters.
        """
        eigenvalues = np.sort(1 - eigenvalues)
        index_largest_gap = np.argmax(np.diff(eigenvalues))
        k = index_largest_gap + 1
        return k

    def generate_k_cluster(self, Y):
        """Cluster the rows of Y into k groups with k-means (step 5).

        Parameters
        ----------
        Y : np.ndarray of shape (n, k)
            Row-normalized embedding of the nodes.

        Returns
        -------
        np.ndarray of shape (n,)
            Cluster label for each row of Y, which is also the label
            of the corresponding node (step 6).
        """
        kmeans = KMeans(n_clusters=self.k, random_state=42, n_init=10)
        kmeans.fit(Y)
        clusters = kmeans.predict(Y)
        return clusters

    def cluster(self, edges, n):
        """Run the full spectral clustering pipeline on a graph.

        Also shows the diagnostic plots and prints the conductance
        of each cluster.

        Parameters
        ----------
        edges : dict[tuple[int, int], float]
            Mapping from an edge (u, v) to its weight, with nodes
            indexed from 0 to n - 1.
        n : int
            Number of nodes.

        Returns
        -------
        np.ndarray of shape (n,)
            Cluster label for each node.
        """
        A = self.create_affinity_matrix(edges, n)
        D_inverse_squared = self.create_inverse_squared_diagonal_matrix(A, n)
        L = self.create_laplacian_matrix(A, D_inverse_squared)
        X, eigenvalues = self.create_matrix_from_eigenvectors(L)
        Y = self.renormalize_matrix_from_eigenvectors(X)
        clusters = self.generate_k_cluster(Y)
        return A, eigenvalues, clusters

    def calculate_internal_external_edges(self, edges, clusters):
        """Count edges inside clusters and edges between clusters.

        Parameters
        ----------
        edges : dict[tuple[int, int], float]
            Mapping from an edge (u, v) to its weight. Each edge is
            counted once, whatever its weight.
        clusters : np.ndarray of shape (n,)
            Cluster label for each node.

        Returns
        -------
        internal_count : int
            Number of edges whose two endpoints are in the same cluster.
        external_count : int
            Number of edges whose endpoints are in different clusters.
        """
        internal_count = 0
        external_count = 0

        for edge in edges.keys():
            u, v = edge
            if clusters[u] == clusters[v]:
                internal_count += 1
            else:
                external_count += 1
        return internal_count, external_count

    def calculate_conductance(self, A, clusters):
        """Compute the conductance of each cluster.

        For a cluster S with complement V \\ S:

            phi(S) = a(S, V \\ S) / min(vol(S), vol(V \\ S))

        where a(S, V \\ S) is the total edge weight leaving S and vol(S)
        is the sum of the degrees of the nodes in S. Values range from
        0 (no edges leave the cluster) to 1; lower is better.

        Parameters
        ----------
        A : np.ndarray of shape (n, n)
            Affinity matrix.
        clusters : np.ndarray of shape (n,)
            Cluster label for each node, from 0 to k - 1.

        Returns
        -------
        conductances : np.ndarray of shape (k,)
            Conductance of each cluster.
        avg_conductance : float
            Mean conductance over all clusters.
        max_conductance : float
            Highest conductance, i.e. the weakest cluster.
        """
        max_conductance = -math.inf
        conductances = np.zeros(self.k, dtype=float)

        for i in range(self.k):
            S = clusters == i

            cut = A[S][:, ~S].sum()
            vol_S = A[S].sum()
            vol_not_S = A[~S].sum()

            conductance = cut / min(vol_S, vol_not_S)

            if conductance > max_conductance:
                max_conductance = conductance

            conductances[i] = conductance

        avg_conductance = np.average(conductances)
        return conductances, avg_conductance, max_conductance

    def calculate_cluster_sizes(self, clusters):
        return np.bincount(clusters)

    def display(self, A, eigenvalues, clusters):
        """Show diagnostic plots of the clustering result.

        Three figures are shown one after another:
        1. Sparsity pattern of A with nodes sorted by cluster, where good
           clusters appear as dense blocks on the diagonal.
        2. The 10 largest eigenvalues of L, to check the eigengap.
        3. The graph drawn with a spring layout, nodes colored by cluster.

        Parameters
        ----------
        A : np.ndarray of shape (n, n)
            Affinity matrix.
        eigenvalues : np.ndarray of shape (n,)
            Eigenvalues of L, in ascending order.
        clusters : np.ndarray of shape (n,)
            Cluster label for each node.
        """
        plt.figure()
        cluster_order = np.argsort(clusters)
        clustered_A = A[np.ix_(cluster_order, cluster_order)]
        plt.title("Clustered Affinity Matrix")
        plt.xlabel("Node j")
        plt.ylabel("Node i")
        plt.spy(clustered_A, markersize=1.2)
        plt.show()

        plt.figure()
        plt.title("Eigenvalues")
        plt.ylabel("Eigenvalues")
        plt.plot(sorted(eigenvalues[-10:], reverse=True))
        plt.show()

        G = nx.from_numpy_array(A)
        plt.figure()
        nx.draw(
            G,
            node_color=clusters,
            node_size=40,
            width=0.5,
            alpha=0.5,
            with_labels=False,
        )
        plt.show()
