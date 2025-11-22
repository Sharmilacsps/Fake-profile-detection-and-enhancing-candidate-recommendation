from results import _build_reco_cache, _normalize_rows
import numpy as np
from annoy import AnnoyIndex
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import time

# Suppose you already have candidates loaded
candidates = [
    {"about": "Software engineer with ML skills", "skills": "Python ML"},
    {"about": "Backend developer", "skills": "Java Spring"},
    # ... add more fake or real candidate profiles
]

# 1. Build embeddings & Annoy index
reco_cache = _build_reco_cache(candidates)
embs = reco_cache["embs"]
ann = reco_cache["ann_index"]

# 2. Benchmark cosine vs annoy
num_queries = 50
top_k = 5
dim = embs.shape[1]

cosine_times, annoy_times, accuracy = [], [], []

for _ in range(num_queries):
    q = np.random.rand(dim).astype(np.float32)
    q /= np.linalg.norm(q)

    # cosine
    t0 = time.time()
    sims = cosine_similarity([q], embs)[0]
    true_nn = np.argsort(-sims)[:top_k]
    cosine_times.append(time.time() - t0)

    # annoy
    t0 = time.time()
    approx_nn = ann.get_nns_by_vector(q.tolist(), top_k)
    annoy_times.append(time.time() - t0)

    # accuracy
    overlap = len(set(true_nn) & set(approx_nn)) / top_k
    accuracy.append(overlap)

# 3. Plot results
print(f"Avg Cosine time: {np.mean(cosine_times):.6f}")
print(f"Avg Annoy time:  {np.mean(annoy_times):.6f}")
print(f"Avg Accuracy:    {np.mean(accuracy)*100:.2f}%")

plt.bar(["Cosine", "Annoy"], [np.mean(cosine_times), np.mean(annoy_times)], color=["blue","green"])
plt.ylabel("Avg Query Time (s)")
plt.title("Cosine vs Annoy ANN")
plt.show()

plt.plot(accuracy, marker="o")
plt.xlabel("Query Index")
plt.ylabel("Accuracy (Overlap %)")
plt.title("Annoy ANN Accuracy vs Cosine")
plt.show()
