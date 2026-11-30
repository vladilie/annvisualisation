import math

import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(page_title="ANN Search Visualizer", page_icon="🧭", layout="wide")
st.title("🧭 ANN Search Visualizer")
st.caption("See how approximate nearest-neighbor indexes search less data, and what they trade for speed.")

st.info(
    "This is a small 2D teaching simulation. It illustrates each index's search idea; its recall, candidate counts, "
    "and storage figures are not production benchmarks."
)


@st.cache_data
def make_points(seed=7):
    rng = np.random.default_rng(seed)
    centers = np.array([[1.5, 2.0], [2.0, 7.5], [5.2, 4.8], [8.0, 2.0], [8.0, 8.0]])
    counts = [34, 34, 34, 34, 34]
    points = np.vstack([rng.normal(center, [0.85, 0.85], (count, 2)) for center, count in zip(centers, counts)])
    points = np.clip(points, 0, 10)
    labels = np.concatenate([[f"Group {i + 1}"] * n for i, n in enumerate(counts)])
    return points, labels


def distances(points, query):
    return np.linalg.norm(points - query, axis=1)


def ivf_candidates(points, query, nprobe):
    # A simple, fixed-centroid stand-in for IVF's learned k-means centroids.
    centroids = np.array([[1.5, 2.0], [2.0, 7.5], [5.2, 4.8], [8.0, 2.0], [8.0, 8.0]])
    assignments = np.argmin(np.linalg.norm(points[:, None, :] - centroids[None, :, :], axis=2), axis=1)
    selected = np.argsort(np.linalg.norm(centroids - query, axis=1))[:nprobe]
    return np.flatnonzero(np.isin(assignments, selected)), centroids[selected]


def lsh_candidates(points, query, bucket_width, neighboring_buckets):
    # Grid hashing stands in for locality-sensitive hash functions.
    cells = np.floor(points / bucket_width).astype(int)
    query_cell = np.floor(query / bucket_width).astype(int)
    radius = 1 if neighboring_buckets else 0
    mask = (np.abs(cells[:, 0] - query_cell[0]) <= radius) & (np.abs(cells[:, 1] - query_cell[1]) <= radius)
    return np.flatnonzero(mask), query_cell


def annoy_candidates(points, query, trees, leaf_budget, seed=13):
    # Random projection trees: visit the query's leaf in several toy trees.
    rng = np.random.default_rng(seed)
    candidate_set = set()
    paths = []
    depth = 5
    for _ in range(trees):
        directions = rng.normal(size=(depth, 2))
        thresholds = rng.uniform(2.0, 8.0, size=depth)
        point_bits = (points @ directions.T >= thresholds).astype(int)
        query_bits = (query @ directions.T >= thresholds).astype(int)
        signatures = np.sum(point_bits * (2 ** np.arange(depth)), axis=1)
        q_signature = int(np.sum(query_bits * (2 ** np.arange(depth))))
        matched = np.flatnonzero(signatures == q_signature)
        candidate_set.update(matched.tolist())
        paths.append(f"leaf {q_signature:05b}")
    candidates = np.array(sorted(candidate_set), dtype=int)
    if len(candidates) > leaf_budget:
        candidates = candidates[np.argsort(distances(points[candidates], query))[:leaf_budget]]
    return candidates, paths


def graph_walk(points, query, k, ef_search, m):
    # A single-layer greedy graph walk, inspired by HNSW (not a full HNSW implementation).
    all_dist = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    neighbors = np.argsort(all_dist, axis=1)[:, 1 : m + 1]
    current = int(np.argmin(np.linalg.norm(points - np.array([0.0, 0.0]), axis=1)))
    visited = {current}
    changed = True
    while changed:
        changed = False
        current_dist = np.linalg.norm(points[current] - query)
        for neighbor in neighbors[current]:
            if np.linalg.norm(points[neighbor] - query) < current_dist:
                current = int(neighbor)
                visited.add(current)
                changed = True
                break
        if len(visited) >= ef_search:
            break
    frontier = list(neighbors[current])
    visited.update(frontier)
    while frontier and len(visited) < ef_search:
        node = frontier.pop(0)
        for neighbor in neighbors[node]:
            neighbor = int(neighbor)
            if neighbor not in visited:
                visited.add(neighbor)
                frontier.append(neighbor)
                if len(visited) >= ef_search:
                    break
    ids = np.array(list(visited), dtype=int)
    ids = ids[np.argsort(distances(points[ids], query))]
    return ids[:ef_search], current


points, labels = make_points()
total = len(points)

with st.sidebar:
    st.header("Query and index settings")
    qx = st.slider("Query X", 0.0, 10.0, 5.5, 0.1)
    qy = st.slider("Query Y", 0.0, 10.0, 5.0, 0.1)
    query = np.array([qx, qy])
    k = st.slider("Neighbors to return (k)", 1, 10, 5)
    algorithm = st.selectbox("Search approach", ["Exact k-NN", "LSH", "IVF", "HNSW-inspired graph walk", "Annoy-style random trees", "Product quantization"])
    st.divider()
    if algorithm == "LSH":
        bucket_width = st.slider("Hash bucket width", 0.8, 4.0, 2.0, 0.2)
        neighbor_buckets = st.toggle("Also search adjacent buckets", True)
    elif algorithm == "IVF":
        nprobe = st.slider("Clusters to inspect (nprobe)", 1, 5, 2)
    elif algorithm == "HNSW-inspired graph walk":
        graph_m = st.slider("Neighbor links per node (M)", 3, 12, 6)
        ef_search = st.slider("Search budget (ef)", 10, 100, 40, 5)
    elif algorithm == "Annoy-style random trees":
        n_trees = st.slider("Number of trees", 1, 12, 6)
        leaf_budget = st.slider("Maximum candidates", 10, 100, 45, 5)
    elif algorithm == "Product quantization":
        quant_step = st.slider("Quantization step", 0.2, 2.0, 0.8, 0.1)


exact_ids = np.argsort(distances(points, query))[:k]
centers_to_show = None
tree_paths = None
graph_entry = None
build_note = "Baseline: no approximate index; every query scans all vectors."

if algorithm == "Exact k-NN":
    candidates = np.arange(total)
    returned = exact_ids
elif algorithm == "LSH":
    candidates, hash_cell = lsh_candidates(points, query, bucket_width, neighbor_buckets)
    build_note = "Simple buckets are quick to build; bucket width and hash design affect recall and candidate count."
    if not len(candidates):
        candidates = np.array([int(np.argmin(distances(points, query)))])
elif algorithm == "IVF":
    candidates, centers_to_show = ivf_candidates(points, query, nprobe)
    build_note = "IVF assigns vectors to k-means clusters; nprobe controls how many nearby clusters are searched."
elif algorithm == "HNSW-inspired graph walk":
    candidates, graph_entry = graph_walk(points, query, k, min(ef_search, total), graph_m)
    build_note = "The toy graph walk explores neighbor links. Full HNSW uses multiple graph layers and more careful search logic."
elif algorithm == "Annoy-style random trees":
    candidates, tree_paths = annoy_candidates(points, query, n_trees, leaf_budget)
    build_note = "Random projection trees route the query to leaves; more trees generally add build and memory cost."
else:
    quantized = np.round(points / quant_step) * quant_step
    approx_dist = np.linalg.norm(quantized - query, axis=1)
    candidates = np.arange(total)
    returned = np.argsort(approx_dist)[:k]
    build_note = "PQ compresses vectors and approximates distances. By itself it can still scan many codes; it is often combined with IVF."

if algorithm not in ["Exact k-NN", "Product quantization"]:
    if len(candidates):
        returned = candidates[np.argsort(distances(points[candidates], query))[:k]]
    else:
        returned = np.array([], dtype=int)

recall = len(set(exact_ids.tolist()) & set(returned.tolist())) / max(1, k)
candidate_fraction = len(candidates) / total

left, right = st.columns([1.6, 1])
with left:
    st.subheader("Vector space and search path")
    categories = np.full(total, "Not inspected", dtype=object)
    categories[candidates] = "Candidate vectors"
    categories[exact_ids] = "Exact top-k"
    categories[returned] = "Returned neighbors"
    categories[np.intersect1d(returned, exact_ids)] = "Returned + exact"
    frame = pd.DataFrame({"x": points[:, 0], "y": points[:, 1], "status": categories, "group": labels})
    extras = [{"x": qx, "y": qy, "status": "Query", "group": "Query"}]
    if centers_to_show is not None:
        extras.extend({"x": c[0], "y": c[1], "status": "Selected centroid", "group": "Centroid"} for c in centers_to_show)
    frame = pd.concat([frame, pd.DataFrame(extras)], ignore_index=True)
    st.scatter_chart(frame, x="x", y="y", color="status", height=470)
    st.caption("Gold shows exact neighbors that were not returned. Red points are ANN results; the combined category marks matches. Blue marks other candidates. The chart is a 2D teaching view, not a realistic embedding space.")

with right:
    st.subheader("Search outcome")
    a, b = st.columns(2)
    a.metric("Recall@k", f"{recall:.0%}", help="Share of exact top-k neighbors returned by this approach.")
    b.metric("Candidates inspected", f"{len(candidates)} / {total}")
    st.progress(float(recall), text="Recall compared with exact k-NN")
    st.progress(float(candidate_fraction), text="Fraction of vectors inspected (lower can mean less query work)")
    st.markdown(f"**Index idea:** {build_note}")
    if algorithm == "LSH":
        st.caption(f"The query falls in hash bucket {tuple(hash_cell)}. Similar vectors are intended to collide in nearby buckets.")
    elif algorithm == "IVF":
        st.caption("The selected cluster centroids are included as separate markers in the chart.")
    elif algorithm == "Annoy-style random trees":
        st.caption("Query leaf signatures across the toy trees: " + ", ".join(tree_paths[:5]))
    elif algorithm == "HNSW-inspired graph walk":
        st.caption(f"The walk's local minimum/entry candidate is vector #{graph_entry + 1}; ef controls the search budget.")
    elif algorithm == "Product quantization":
        st.caption(f"Coarse quantization step: {quant_step}. Approximate ranking can differ from exact ranking even though this toy scans all codes.")

if algorithm == "IVF" and centers_to_show is not None:
    st.markdown("**Nearest cluster centroids selected for this query:** " + ", ".join(f"({x:.1f}, {y:.1f})" for x, y in centers_to_show))

st.divider()
tab_algorithms, tab_metrics, tab_guide = st.tabs(["Algorithm concepts", "Trade-off metrics", "Choosing an index"])

with tab_algorithms:
    st.markdown("""
    | Approach | How it narrows or speeds search | Typical trade-off |
    |---|---|---|
    | **LSH** | Hashes similar vectors into the same buckets; search nearby buckets. | Simple and quick to build, but may miss neighbors or inspect many candidates. |
    | **HNSW** | Navigates a multilayer graph whose nodes are vectors and edges connect nearby vectors. | Fast, high recall; graph construction takes time and memory. |
    | **Product quantization (PQ)** | Stores compact codes for vector subvectors and estimates distances from those codes. | Much smaller index and faster distance work, with some accuracy loss. |
    | **IVF** | Clusters vectors; inspect only clusters whose centroids are closest to the query. | `nprobe` balances query work and recall; often paired with PQ. |
    | **Annoy** | Builds multiple random projection trees and gathers candidates from matching leaves. | Tree count trades memory/build work against search coverage. |
    | **Exact k-NN** | Scores every vector and returns the exact top-k. | Precise baseline, but query work grows with the entire dataset. |
    """)

with tab_metrics:
    st.markdown("### Four measures to compare")
    st.markdown("""
    | Metric | Meaning | Questions it helps answer |
    |---|---|---|
    | **Recall** | Fraction of the true nearest neighbors found. | How much retrieval accuracy can we trade for speed? |
    | **QPS** | Queries the system handles per second. | Can it meet traffic and latency needs? |
    | **Build time** | Time to create or refresh the index. | How costly is frequent reindexing? |
    | **Index size** | Memory or storage used by the index. | Can the index fit within the storage budget? |
    """)
    st.warning("The live Recall@k is calculated on this toy dataset. Candidate fraction is only a rough query-work proxy; actual QPS and latency depend on implementation, hardware, data size, and concurrency. The storage ratio is intentionally not presented as a live benchmark.")

with tab_guide:
    st.markdown("""
    - **Need very fast queries and can afford memory and index-build time?** HNSW is a common option to evaluate.
    - **Need to minimize vector storage?** Evaluate PQ, often with IVF, and measure the recall loss.
    - **Need a simpler structure or frequent rebuilds?** Compare LSH or tree-based approaches such as Annoy on your data.
    - **Have a large dataset and want to limit candidates by region?** Tune IVF's number of clusters and `nprobe` together.
    - **Need a trustworthy baseline?** Compare every ANN result with exact k-NN on a representative sample.

    Smaller document chunks create more vectors. That increases embedding generation, indexing, and storage work, and can also make search more expensive. Choose chunk size and ANN settings together, then evaluate retrieval quality, latency, build time, storage, and cost.
    """)

st.caption("Learning demo · Synthetic 2D vectors · No external model or vector database required")
