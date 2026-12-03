import argparse
import time
from collections import defaultdict
from urllib.request import urlopen

import pandas as pd

from pipeline import SpectralClustering

DEFAULT_URL = "https://stream-web-stanford.s3.eu-north-1.amazonaws.com/example1.dat"


def get_real_dataset(url):
    edges = defaultdict(int)
    n = 0

    with urlopen(url) as file:
        for line in file:
            connection = line.decode("utf-8").split(",")
            u, v = int(connection[0]) - 1, int(connection[1]) - 1

            if u == v:
                continue

            max_u_v = max(u, v)

            edge = (min(u, v), max_u_v)

            edges[edge] += 1
            if max_u_v > n:
                n = max_u_v
    return edges, n + 1


def execute(edges, n, k=None):
    sc = SpectralClustering(k)

    print("Number of distinct edges:", len(edges))
    print("Number of distinct nodes:", n)
    start_time = time.time()
    A, eigenvalues, clusters = sc.cluster(edges, n)
    print("Number of clusters", sc.k)
    print("Elapsed time:", time.time() - start_time)

    internal_count, external_count = sc.calculate_internal_external_edges(
        edges, clusters
    )

    print("Number of internal edges:", internal_count)
    print("Number of external edges:", external_count)

    conductances, avg_conductance, max_conductance = sc.calculate_conductance(
        A, clusters
    )
    for i in range(len(conductances)):
        print(f"Conductance for cluster {i}: {conductances[i]}")
    print("Max conductance:", max_conductance)
    print("Avg conductance:", avg_conductance)

    sizes = sc.calculate_cluster_sizes(clusters)
    for i in range(len(sizes)):
        print(f"Size of cluster {i}: {sizes[i]}")

    sc.display(A, eigenvalues, clusters)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Spectral clustering (Ng, Jordan & Weiss, 2001) on a graph edge list."
    )
    parser.add_argument(
        "--dataset-url",
        type=str,
        default="DEFAULT_URL",
        help="Path or URL to the edge list dataset (default: example1.dat).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Number of clusters. If omitted, k is estimated with the eigengap.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    edges, n = get_real_dataset(args.dataset_url)
    execute(edges, n, args.k)
