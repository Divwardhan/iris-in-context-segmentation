# import torch

# ckpt = torch.load(
#     "outputs/fedlfp_final/checkpoints/checkpoint_iter_2100.pth",
#     map_location="cpu",
#     weights_only=False
# )
# print(type(ckpt))
# print(ckpt.keys())
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity

CHECKPOINT = (
    "outputs/fedlfp_final/checkpoints/"
    "checkpoint_iter_2100.pth"
)

OUTDIR = "outputs/fedlfp_final/semantic_analysis"
os.makedirs(OUTDIR, exist_ok=True)

print("Loading checkpoint...")

ckpt = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

# =====================================================
# LOAD PROTOTYPES
# =====================================================

mb_A = ckpt["memory_bank_A"]
mb_B = ckpt["memory_bank_B"]

print("\nMemory Bank A keys:")
print(mb_A.keys())

print("\nMemory Bank B keys:")
print(mb_B.keys())

# -----------------------------------------------------
# Flatten helper
# -----------------------------------------------------

def flatten_proto(x):

    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()

    return x.reshape(-1)

# =====================================================
# EXTRACT PROTOTYPES
# =====================================================

prototypes = {}
labels = []

for k, v in mb_A.items():

    name = f"A_{k}"
    prototypes[name] = flatten_proto(v)
    labels.append(name)

for k, v in mb_B.items():

    name = f"B_{k}"
    prototypes[name] = flatten_proto(v)
    labels.append(name)

print("\nLoaded prototypes:")
print(labels)

# =====================================================
# COSINE SIMILARITY MATRIX
# =====================================================

X = np.stack([prototypes[k] for k in labels])

sim = cosine_similarity(X)

plt.figure(figsize=(8, 6))

sns.heatmap(
    sim,
    annot=True,
    fmt=".3f",
    xticklabels=labels,
    yticklabels=labels,
    cmap="viridis"
)

plt.title("Prototype Cosine Similarity Matrix")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTDIR,
        "prototype_similarity_matrix.png"
    ),
    dpi=300
)

plt.close()

# =====================================================
# DISTANCE MATRIX
# =====================================================

N = len(labels)

dist = np.zeros((N, N))

for i in range(N):
    for j in range(N):

        dist[i, j] = np.linalg.norm(
            X[i] - X[j]
        )

plt.figure(figsize=(8, 6))

sns.heatmap(
    dist,
    annot=True,
    fmt=".3f",
    xticklabels=labels,
    yticklabels=labels,
    cmap="magma"
)

plt.title("Prototype Euclidean Distance Matrix")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTDIR,
        "prototype_distance_matrix.png"
    ),
    dpi=300
)

plt.close()

# =====================================================
# LP vs GP
# =====================================================

print("\nChecking global prototypes...")

gps = ckpt["global_prototypes_stack"]

print(type(gps))

try:
    print("Shape:", gps.shape)
except:
    pass

# =====================================================
# TEXT REPORT
# =====================================================

report_path = os.path.join(
    OUTDIR,
    "semantic_report.txt"
)

with open(report_path, "w") as f:

    f.write(
        "===================================\n"
    )

    f.write(
        "PROTOTYPE SEMANTIC ANALYSIS\n"
    )

    f.write(
        "===================================\n\n"
    )

    f.write("Labels:\n")

    for l in labels:
        f.write(f"{l}\n")

    f.write("\n\n")

    f.write(
        "COSINE SIMILARITY MATRIX\n\n"
    )

    f.write(
        np.array2string(
            sim,
            precision=4
        )
    )

    f.write("\n\n")

    f.write(
        "EUCLIDEAN DISTANCE MATRIX\n\n"
    )

    f.write(
        np.array2string(
            dist,
            precision=4
        )
    )

print("\nDone.")
print("Results saved to:")
print(OUTDIR)