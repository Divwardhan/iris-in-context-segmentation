"""
STRICT LABELED FED-PROTO + FEDPCL PIPELINE (RESUMABLE FRAMEWORK)
- Checkpointing at 600, 900, 1200... (D:\fedlfp_cache\)
- Perfect RNG state restoration (Torch, CUDA, Numpy, Python)
- Option B Confidence (S = c_pred * c_compact), Q isolated.
- 9x256 geometric aggregation via Flattened Weighted KMeans.
- Token-wise re-normalization on global prototypes.
"""

import sys
import math
import json
import random
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset, ConcatDataset
from torch.optim.lr_scheduler import CosineAnnealingLR

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# ================= IRIS IMPORTS =================
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from iris.data import DatasetSplit, build_dataset
from iris.model import IrisModel
from iris.model.tuning import DiceCrossEntropyLoss
from iris.training import set_global_seed
from iris.training.lamb import Lamb
from train_with_metrics import MetricsTracker, OffsetDataset

# ================= CHECKPOINTING LOGIC =================

def save_checkpoint(cache_dir, iteration, model_A, model_B, opt_A, opt_B, sch_A, sch_B, 
                    hist_A, hist_B, entropies_A, entropies_B, weight_history, 
                    best_val_A, best_val_B, global_prototypes_stack):
    
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    file_path = cache_path / f"checkpoint_iter_{iteration}.pth"
    
    checkpoint = {
        'iteration': iteration,
        'model_A_state_dict': model_A.state_dict(),
        'model_B_state_dict': model_B.state_dict(),
        'opt_A_state_dict': opt_A.state_dict(),
        'opt_B_state_dict': opt_B.state_dict(),
        'sch_A_state_dict': sch_A.state_dict(),
        'sch_B_state_dict': sch_B.state_dict(),
        'memory_bank_A': model_A.memory_bank.storage,
        'memory_bank_B': model_B.memory_bank.storage,
        'hist_A': hist_A,
        'hist_B': hist_B,
        'entropies_A': entropies_A,
        'entropies_B': entropies_B,
        'weight_history': weight_history,
        'best_val_A': best_val_A,
        'best_val_B': best_val_B,
        'global_prototypes_stack': global_prototypes_stack, # ADD THIS LINE
        'rng_state_torch': torch.get_rng_state(),
        'rng_state_cuda': torch.cuda.get_rng_state_all(),
        'rng_state_numpy': np.random.get_state(),
        'rng_state_python': random.getstate()
    }
    
    torch.save(checkpoint, file_path)
    print(f"💾 Checkpoint successfully saved at Iteration {iteration} -> {file_path}")

def plot_lfp_clusters(client_data_list, global_stack, labels, lw_weights, out_dir, iteration):
    plot_dir = Path(out_dir) / "cluster_visualizations"
    plot_dir.mkdir(parents=True, exist_ok=True)
    
    vectors, plot_labels, colors, sizes, markers = [], [], [], [], []
    cluster_colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:purple', 'tab:cyan']
    
    # 1. Add Local Prototypes
    for idx, item in enumerate(client_data_list):
        vectors.append(item["prototype"].view(-1).cpu().numpy()) # Flatten for PCA
        plot_labels.append(f"{item['client']}_{item['class_id']}")
        colors.append(cluster_colors[labels[idx] % len(cluster_colors)])
        sizes.append(max(50, lw_weights[idx] * 1000)) # Size based on LW
        markers.append('o')
        
    # 2. Add Global Centroids (Red Stars)
    if global_stack is not None:
        for c in range(global_stack.shape[0]):
            vectors.append(global_stack[c].view(-1).cpu().numpy())
            plot_labels.append(f"Global_{c}")
            colors.append('red')
            sizes.append(300)
            markers.append('*')
            
    pca = PCA(n_components=2)
    v_2d = pca.fit_transform(vectors)
    
    plt.figure(figsize=(10, 8))
    for i in range(len(v_2d)):
        plt.scatter(v_2d[i,0], v_2d[i,1], c=colors[i], s=sizes[i], marker=markers[i], edgecolors='k', alpha=0.8)
        plt.text(v_2d[i,0]+0.02, v_2d[i,1]+0.02, plot_labels[i], fontsize=9)
        
    plt.title(f"FedLFP KMeans Clusters (Iter {iteration})\nSize = LW Weight", fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.savefig(plot_dir / f"lfp_clusters_iter_{iteration}.png", dpi=300)
    plt.close()

def load_checkpoint(cache_dir, target_iteration, model_A, model_B, opt_A, opt_B, sch_A, sch_B,device):
    file_path = Path(cache_dir) / f"checkpoint_iter_{target_iteration}.pth"
    
    if not file_path.exists():
        raise FileNotFoundError(f"CRITICAL ERROR: Cannot resume. Checkpoint not found at {file_path}")
        
    print(f"🔄 Loading Checkpoint from Iteration {target_iteration}...")
    checkpoint =torch.load(file_path, map_location=device, weights_only=False)
    
    # Integrity Check 1: Iteration match
    assert checkpoint['iteration'] == target_iteration, f"File iteration {checkpoint['iteration']} != Requested {target_iteration}"
    
    model_A.load_state_dict(checkpoint['model_A_state_dict'])
    model_B.load_state_dict(checkpoint['model_B_state_dict'])
    opt_A.load_state_dict(checkpoint['opt_A_state_dict'])
    opt_B.load_state_dict(checkpoint['opt_B_state_dict'])
    sch_A.load_state_dict(checkpoint['sch_A_state_dict'])
    sch_B.load_state_dict(checkpoint['sch_B_state_dict'])
    
    model_A.memory_bank.storage = checkpoint['memory_bank_A']
    model_B.memory_bank.storage = checkpoint['memory_bank_B']
    
    # Integrity Check 2: Memory Bank Dimensions
    for cid, tensor in model_A.memory_bank.storage.items():
        assert tensor.shape[-1] == 256, f"Corrupt Memory Bank A! Expected 256 dims, got {tensor.shape}"
    for cid, tensor in model_B.memory_bank.storage.items():
        assert tensor.shape[-1] == 256, f"Corrupt Memory Bank B! Expected 256 dims, got {tensor.shape}"
        
    # torch.set_rng_state(checkpoint['rng_state_torch'])
    # torch.cuda.set_rng_state_all(checkpoint['rng_state_cuda'])
    #changed code-
    # Force the RNG tensors back to CPU, because map_location="cuda" moved them to GPU!
    torch.set_rng_state(checkpoint['rng_state_torch'].cpu())
    
    cuda_states = checkpoint['rng_state_cuda']
    if isinstance(cuda_states, (list, tuple)):
        cuda_states = [s.cpu() if torch.is_tensor(s) else s for s in cuda_states]
    else:
        cuda_states = cuda_states.cpu() if torch.is_tensor(cuda_states) else cuda_states
        
    torch.cuda.set_rng_state_all(cuda_states)
    np.random.set_state(checkpoint['rng_state_numpy'])
    random.setstate(checkpoint['rng_state_python'])
    
    print(f"✅ State restored perfectly. Resuming from Iteration {target_iteration}.")
    
    return (checkpoint['hist_A'], checkpoint['hist_B'], 
            checkpoint['entropies_A'], checkpoint['entropies_B'], 
            checkpoint['weight_history'], 
            checkpoint['best_val_A'], checkpoint['best_val_B'],
            checkpoint['global_prototypes_stack']) # ADD THIS LINE

# ================= MATH & AGGREGATION =================

def compute_prototype_stats_9x256(memory_bank_tensor, true_n_samples, avg_logit_mag, tau_r=0.1):
    norm_tensor = F.normalize(memory_bank_tensor, p=2, dim=1)
    center = F.normalize(norm_tensor.mean(dim=0), dim=0) 
    cos_sim = torch.matmul(norm_tensor, center)
    r = (1.0 - cos_sim).mean().item()
    c_compact = math.exp(-r / tau_r)
    
    # Option A: Absolute Logit Magnitude scaling (prevents entropy saturation)
    # Assuming avg_logit_mag is scaled between 0 and 1 via normalization elsewhere,
    # or just using the raw magnitude clamped.
    c_pred = 1.0 - math.exp(-avg_logit_mag)
    c_pred = max(0.05, min(1.0, c_pred))  # Clamp to prevent extreme values
    
    # S contains NO c_count to prevent double-weighting on server
    S = c_compact * c_pred
    S = max(0.05, min(1.0, S)) 
    
    return norm_tensor, true_n_samples, S

def fedlfp_server_aggregation(client_data_list, K, device="cpu"):
    num_lp = len(client_data_list)
    if num_lp < K:
        return None
    #contrastive learning for LP aggregation=
    # =====================================================
    # SERVER CONTRASTIVE REFINEMENT
    # LP
    # ↓
    # Cross-client mutual positives
    # ↓
    # Cosine Pull Loss
    # ↓
    # 1 refinement step
    # ↓
    # Refined LP
    # =====================================================

    alpha = 0.1#changed from 0.05 

    num_clients = len(client_data_list)

    # Store refined prototypes
    refined_prototypes = {}

    # -----------------------------------------------------
    # Build cross-client similarity matrix
    # -----------------------------------------------------

    for i in range(num_clients):

        proto_i = client_data_list[i]["prototype"]
        client_i = client_data_list[i]["client"]

        best_sim = -1.0
        best_j = None

        for j in range(num_clients):

            if i == j:
                continue

            client_j = client_data_list[j]["client"]

            # ONLY CROSS-CLIENT
            if client_i == client_j:
                continue

            proto_j = client_data_list[j]["prototype"]

            sim = F.cosine_similarity(
                proto_i.view(1, -1),
                proto_j.view(1, -1),
                dim=1
            ).item()

            if sim > best_sim:
                best_sim = sim
                best_j = j

        refined_prototypes[i] = {
            "best_j": best_j,
            "best_sim": best_sim
        }

    # -----------------------------------------------------
    # Mutual Cross-Client Positives
    # -----------------------------------------------------

    mutual_pairs = []

    for i in range(num_clients):

        j = refined_prototypes[i]["best_j"]

        if j is None:
            continue

        if refined_prototypes[j]["best_j"] == i:

            pair = tuple(sorted([i, j]))

            if pair not in mutual_pairs:
                mutual_pairs.append(pair)


    # -----------------------------------------------------
    # BEFORE REFINEMENT
    # -----------------------------------------------------

    if len(mutual_pairs) > 0:

        print("\nBefore Refinement")

        for i, j in mutual_pairs:

            before_sim = F.cosine_similarity(
                client_data_list[i]["prototype"].flatten(),
                client_data_list[j]["prototype"].flatten(),
                dim=0
            )

            print(
                f"{client_data_list[i]['client']}_{client_data_list[i]['class_id']}"
                f" <-> "
                f"{client_data_list[j]['client']}_{client_data_list[j]['class_id']}"
                f" = {before_sim.item():.4f}"
            )

    # -----------------------------------------------------
    # refined Pull Update
    # -----------------------------------------------------
    REFINE_STEPS = 5
    
    for _ in range(REFINE_STEPS):
        for i, j in mutual_pairs:

            P_i = client_data_list[i]["prototype"].clone()
            P_j = client_data_list[j]["prototype"].clone()

            # one pull step

            P_i_new = (1.0 - alpha) * P_i + alpha * P_j
            P_j_new = (1.0 - alpha) * P_j + alpha * P_i

            # renormalize

            P_i_new = F.normalize(P_i_new, p=2, dim=1)
            P_j_new = F.normalize(P_j_new, p=2, dim=1)

            client_data_list[i]["prototype"] = P_i_new
            client_data_list[j]["prototype"] = P_j_new


    # -----------------------------------------------------
    # AFTER REFINEMENT
    # -----------------------------------------------------

    if len(mutual_pairs) > 0:

        print("\nAfter Refinement")

        for i, j in mutual_pairs:

            after_sim = F.cosine_similarity(
                client_data_list[i]["prototype"].flatten(),
                client_data_list[j]["prototype"].flatten(),
                dim=0
            )

            print(
                f"{client_data_list[i]['client']}_{client_data_list[i]['class_id']}"
                f" <-> "
                f"{client_data_list[j]['client']}_{client_data_list[j]['class_id']}"
                f" = {after_sim.item():.4f}"
            )

    # -----------------------------------------------------
    # Logging
    # -----------------------------------------------------

    if len(mutual_pairs) > 0:

        print("\n🔗 Mutual Cross-Client Positive Pairs")

        for i, j in mutual_pairs:

            c1 = client_data_list[i]["client"]
            id1 = client_data_list[i]["class_id"]

            c2 = client_data_list[j]["client"]
            id2 = client_data_list[j]["class_id"]

            print(
                f"{c1}_{id1} <--> {c2}_{id2}"
            )

    total_q = sum(item["q"] for item in client_data_list)
    total_s = sum(item["s"] for item in client_data_list)
    
    flattened_vectors, lw_weights = [], []
    
    for item in client_data_list:
        qw_r = item["q"] / (total_q + 1e-8)
        sw_r = item["s"] / (total_s + 1e-8)
        lw_r = (num_lp * qw_r) + (num_lp * sw_r)
        
        item["lw"] = lw_r
        lw_weights.append(lw_r)
        flattened_vectors.append(item["prototype"].view(-1).cpu().numpy())
        
    # flattened_vectors = np.array(flattened_vectors)
    # lw_weights = np.array(lw_weights)
    
    # kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
    # labels = kmeans.fit_predict(flattened_vectors, sample_weight=lw_weights)

    # global_prototypes = []
    # for c in range(K):
    #     cluster_indices = np.where(labels == c)[0]
    #     if len(cluster_indices) == 0: continue

    #     G_c = torch.zeros_like(client_data_list[0]["prototype"]).to(device)
    #     sum_lw = 0.0

    #     for idx in cluster_indices:
    #         w_i = lw_weights[idx]
    #         G_c += (w_i * client_data_list[idx]["prototype"].to(device))
    #         sum_lw += w_i

    #     G_c = G_c / (sum_lw + 1e-8)
    #     G_c = F.normalize(G_c, p=2, dim=1) # Re-normalize to Hypersphere
    #     global_prototypes.append(G_c)

    # return torch.stack(global_prototypes)
    flattened_vectors = np.array(flattened_vectors)
    lw_weights = np.array(lw_weights)
    
    # ISSUE 2 FIXED: Use Sklearn Centroids Directly
    kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
    kmeans.fit(flattened_vectors, sample_weight=lw_weights)
    labels = kmeans.labels_

    # 🚨 GPT SANITY PRINTS ADDED
    print(f"📊 Clustered {len(client_data_list)} prototypes into {K} centroids")
    print(f"⚖️ LW range: {min(lw_weights):.3f} - {max(lw_weights):.3f}")
    
    centroids = kmeans.cluster_centers_
    global_prototypes = []
    
    for c in range(K):
        # Convert 2304D numpy array back to 9x256 torch tensor
        G_c = torch.tensor(centroids[c], dtype=torch.float32, device=device).view(9, 256)
        # Token-wise re-normalization to snap back to the Hypersphere
        G_c = F.normalize(G_c, p=2, dim=1) 
        global_prototypes.append(G_c)

    return torch.stack(global_prototypes),labels,lw_weights

def fedlfp_contrastive_loss(local_tfs, local_pt, global_prototypes_stack, tau=0.05, rho=1.0):
    B = local_tfs.shape[0]
    K = global_prototypes_stack.shape[0]
    
    z_a = F.normalize(local_tfs.view(B, -1), p=2, dim=1)
    l_i = F.normalize(local_pt.view(1, -1), p=2, dim=1)
    G = F.normalize(global_prototypes_stack.view(K, -1), p=2, dim=1)
    
    sim_z_G = torch.mm(z_a, G.t()) 
    dissim_z_G = torch.exp(-rho * sim_z_G)
    probs_z_G = F.softmax(sim_z_G / tau, dim=1)
    L_gp_emb = torch.sum(dissim_z_G * probs_z_G, dim=1).mean()
    
    sim_l_G = torch.mm(l_i, G.t())
    dissim_l_G = torch.exp(-rho * sim_l_G)
    probs_l_G = F.softmax(sim_l_G / tau, dim=1)
    L_gp_lp = torch.sum(dissim_l_G * probs_l_G, dim=1).mean()
    
    return L_gp_emb + L_gp_lp

# ================= VALIDATION =================

def validate_client(model, val_dataset, criterion, device, num_samples=10):
    model.eval()
    losses, dices = [], []
    with torch.no_grad():
        for idx in range(min(num_samples, len(val_dataset))):
            sample = val_dataset[idx]
            img = sample["image"].unsqueeze(0).to(device)
            mask = sample["mask"].unsqueeze(0).to(device)
            bin_mask = (mask > 0).float()
            if bin_mask.dim() == 4: bin_mask = bin_mask.unsqueeze(1)

            out = model.encode_support(img, bin_mask)
            logits = model(img, out["task_embeddings"])["logits"]
            loss = criterion(logits, bin_mask)

            pred = torch.sigmoid(logits) > 0.5
            inter = (pred * bin_mask).sum()
            union = pred.sum() + bin_mask.sum()
            dice = (2.0 * inter / (union + 1e-6)).item()

            losses.append(loss.item())
            dices.append(dice)
    model.train()
    return np.mean(losses), np.mean(dices)

# ================= MAIN TRAINING =================

def train_fedlfp_simulation(iterations=3000, warmup_iters=600, server_freq=300, dataset_root=None, resume_from=None):
    set_global_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

    print(f"Running on {device}")
    
    # cache_dir = r"D:\fedlfp_cache"
    # output_dir = Path("outputs/fedlfp_final")
    # output_dir.mkdir(parents=True, exist_ok=True)
    output_dir = Path("outputs/fedlfp_final")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Put checkpoints right inside the output folder!
    cache_dir = output_dir / "checkpoints"
    cache_dir.mkdir(parents=True, exist_ok=True)

    

    # ================= DATASETS =================
    print("Loading datasets...")
    acdc_train = build_dataset("acdc", root=dataset_root or Path("datasets/acdc"), split=DatasetSplit.TRAIN)
    brain_train = build_dataset("msd_brain_tumor", root=dataset_root or Path("datasets/msd_brain_tumor"), split=DatasetSplit.TRAIN)
    spleen_train = build_dataset("msd_spleen", root=dataset_root or Path("datasets/msd_spleen"), split=DatasetSplit.TRAIN)

    acdc_val = build_dataset("acdc", root=dataset_root or Path("datasets/acdc"), split=DatasetSplit.VALID)
    brain_val = build_dataset("msd_brain_tumor", root=dataset_root or Path("datasets/msd_brain_tumor"), split=DatasetSplit.VALID)
    spleen_val = build_dataset("msd_spleen", root=dataset_root or Path("datasets/msd_spleen"), split=DatasetSplit.VALID)

    num_acdc_A, num_brain_A = min(35, len(acdc_train)), min(25, len(brain_train))
    num_acdc_B, num_spleen_B = min(24, len(acdc_train) - num_acdc_A), min(36, len(spleen_train))

    true_counts_A = {1: num_acdc_A, 11: num_brain_A}
    true_counts_B = {1: num_acdc_B, 21: num_spleen_B}

    dataset_A = ConcatDataset([OffsetDataset(Subset(acdc_train, list(range(num_acdc_A))), 0), OffsetDataset(Subset(brain_train, list(range(num_brain_A))), 10)])
    dataset_B = ConcatDataset([OffsetDataset(Subset(acdc_train, list(range(num_acdc_A, num_acdc_A + num_acdc_B))), 0), OffsetDataset(Subset(spleen_train, list(range(num_spleen_B))), 20)])
    val_dataset_A = ConcatDataset([OffsetDataset(acdc_val, 0), OffsetDataset(brain_val, 10)])
    val_dataset_B = ConcatDataset([OffsetDataset(acdc_val, 0), OffsetDataset(spleen_val, 20)])

    # ================= MODELS & OPTIMIZERS =================
    volume_shape = (128, 128, 128)
    model_A = IrisModel(in_channels=1, base_channels=16, num_query_tokens=8, volume_shape=volume_shape, use_memory_bank=True).to(device)
    model_B = IrisModel(in_channels=1, base_channels=16, num_query_tokens=8, volume_shape=volume_shape, use_memory_bank=True).to(device)
    model_B.load_state_dict(model_A.state_dict())

    opt_A = Lamb(model_A.parameters(), lr=1e-4, weight_decay=1e-5)
    opt_B = Lamb(model_B.parameters(), lr=1e-4, weight_decay=1e-5)
    sch_A = CosineAnnealingLR(opt_A, T_max=iterations, eta_min=1e-6)
    sch_B = CosineAnnealingLR(opt_B, T_max=iterations, eta_min=1e-6)
    criterion = DiceCrossEntropyLoss()

    # ================= STATE VARIABLES =================
    entropies_A, entropies_B = defaultdict(list), defaultdict(list)
    hist_A = {"loss": [], "dice": [], "lr": [],"contrastive_loss": []}
    hist_B = {"loss": [], "dice": [], "lr": [],"contrastive_loss": []}
    weight_history = []
    prev_lp_state = {} # To track Prototype Drift
    global_prototypes_stack = None
    best_val_dice_A, best_val_dice_B = 0.0, 0.0
    start_iter = 0

    # ================= RESUME LOGIC =================
    if resume_from is not None:
        (hist_A, hist_B, entropies_A, entropies_B, weight_history, 
         best_val_dice_A, best_val_dice_B, global_prototypes_stack) = load_checkpoint(
            cache_dir, resume_from, model_A, model_B, opt_A, opt_B, sch_A, sch_B,device
        )
        start_iter = resume_from

    print("Datasets loaded! Starting training loop...")

    for iteration in range(start_iter, iterations):
        
        if iteration == start_iter:
            print("Successfully entered training loop. Running sanity checks...")

        # ================= SERVER AGGREGATION =================
        # Server waits until the FIRST confidence tracking window (600-900) is finished
        if iteration >= warmup_iters + server_freq and (iteration - warmup_iters) % 100 == 0: #changed server_freq to 100
            print(f"\n[ITER {iteration}] SERVER UPDATE")
            client_data_list = []

            # Client A
            for cid, tensor in model_A.memory_bank.storage.items():
                if len(entropies_A[cid]) == 0: continue
                # Absolute Logit Magnitude mean
                avg_mag = np.mean(entropies_A[cid]) 
                z, q, s = compute_prototype_stats_9x256(tensor, true_counts_A.get(cid, 1), avg_mag)
                client_data_list.append({"client": "A", "class_id": cid, "prototype": z, "q": q, "s": s})

            # Client B
            for cid, tensor in model_B.memory_bank.storage.items():
                if len(entropies_B[cid]) == 0: continue
                avg_mag = np.mean(entropies_B[cid])
                z, q, s = compute_prototype_stats_9x256(tensor, true_counts_B.get(cid, 1), avg_mag)
                client_data_list.append({"client": "B", "class_id": cid, "prototype": z, "q": q, "s": s})

            # global_prototypes_stack = fedlfp_server_aggregation(client_data_list, K=3, device=device)
            # # 🚨 BUG 3 FIXED: Extract and log the weights for your graphs
            # log_entry = {"iteration": iteration, "A": {}, "B": {}}
            # for item in client_data_list:
            #     log_entry[item["client"]][item["class_id"]] = {
            #         "q": item["q"], 
            #         "s": item["s"], 
            #         "lw": item.get("lw", 0.0) # Captured directly from the server function
            #     }
            # weight_history.append(log_entry)

            # # 🚨 OPTIONAL SANITY PRINT FIXED: Ensure shape is exactly [3, 9, 256]
            # if global_prototypes_stack is not None and iteration <= warmup_iters + server_freq:
            #     print(f"🔍 SANITY CHECK: Global Prototypes Shape -> {global_prototypes_stack.shape}")
            # Call Server Aggregation unpacking all 3 variables
            # 🚨 BUG 3 FIXED: Safely handle the Server Aggregation return
            server_out = fedlfp_server_aggregation(client_data_list, K=3, device=device)
            
            if server_out is not None:
                global_prototypes_stack, cluster_labels, lw_weights = server_out
                
                # 1. Plot Real-Time Clusters
                plot_lfp_clusters(client_data_list, global_prototypes_stack, cluster_labels, lw_weights, output_dir, iteration)
                
                # 2. Compute Advanced Federation Metrics
                log_entry = {"iteration": iteration, "A": {}, "B": {}}
                for idx, item in enumerate(client_data_list):
                    client_id, class_id = item["client"], item["class_id"]
                    
                    # 🚨 LOGICAL BUG FIXED: Normalize the flattened vectors to guarantee true Cosine Similarity [-1.0, 1.0]
                    lp_flat = F.normalize(item["prototype"].view(1, -1), p=2, dim=1)
                    G_flat = F.normalize(global_prototypes_stack.view(3, -1), p=2, dim=1)
                    
                    # Closest Global Prototype (Distance & Sim)
                    sims = torch.mm(lp_flat, G_flat.t())
                    max_sim, best_g_idx = sims.max(dim=1)
                    closest_g = G_flat[best_g_idx]
                    dist_to_g = torch.norm(lp_flat - closest_g, p=2).item()
                    
                    # Drift (from previous round)
                    drift = 0.0
                    state_key = f"{client_id}_{class_id}"
                    if state_key in prev_lp_state:
                        drift = torch.norm(lp_flat - prev_lp_state[state_key], p=2).item()
                    prev_lp_state[state_key] = lp_flat.clone()
                    
                    log_entry[client_id][class_id] = {
                        "q": item["q"], "s": item["s"], "lw": lw_weights[idx],
                        "sim_to_global": max_sim.item(), "dist_to_global": dist_to_g, "drift": drift
                    }
                weight_history.append(log_entry)

                if iteration <= warmup_iters + server_freq:
                    print(f"🔍 SANITY CHECK: Global Prototypes Shape -> {global_prototypes_stack.shape}")

            # Clear arrays for the next tracking window (do this whether server_out is None or not)
            
            entropies_A.clear()
            entropies_B.clear()

        # ================= CLIENT A =================
        model_A.train()
        sample_A = dataset_A[torch.randint(0, len(dataset_A), (1,)).item()]
        img_A, mask_A = sample_A["image"].unsqueeze(0).to(device), sample_A["mask"].unsqueeze(0).to(device)
        
        unique_ids_A = torch.unique(mask_A)
        real_id_A = int(unique_ids_A[unique_ids_A > 0].min().item()) if len(unique_ids_A[unique_ids_A > 0]) > 0 else 1
        bin_mask_A = (mask_A > 0).float()
        if bin_mask_A.dim() == 4: bin_mask_A = bin_mask_A.unsqueeze(1)

        opt_A.zero_grad()
        out_A = model_A.encode_support(img_A, bin_mask_A)
        model_A.memory_bank.update_episode(out_A["task_embeddings"], [[real_id_A]])
        
        logits_A = model_A(img_A, out_A["task_embeddings"])["logits"]
        loss_A = criterion(logits_A, bin_mask_A)

        with torch.no_grad():
            pred_A = torch.sigmoid(logits_A) > 0.5
            dice_A = (2.0 * (pred_A * bin_mask_A).sum() / (pred_A.sum() + bin_mask_A.sum() + 1e-6)).item()
            
            if iteration >= warmup_iters:
                # Option A: Absolute logit magnitude tracking
                mag_A = torch.abs(logits_A)
                if bin_mask_A.sum() > 0:
                    mean_mag_A = (mag_A * bin_mask_A).sum() / bin_mask_A.sum()
                else:
                    mean_mag_A = mag_A.mean()
                entropies_A[real_id_A].append(mean_mag_A.item())

        # if global_prototypes_stack is not None:
        #     safe_tokens_A = out_A["task_embeddings"].reshape(1, 9, 256)
        #     local_pt_A = model_A.memory_bank.storage[real_id_A]
        #     loss_A += 0.1 * fedlfp_contrastive_loss(safe_tokens_A, local_pt_A, global_prototypes_stack)
        cont_loss_A = 0.0
        if global_prototypes_stack is not None:
            safe_tokens_A = out_A["task_embeddings"].reshape(1, 9, 256)
            local_pt_A = model_A.memory_bank.storage[real_id_A]
            c_loss = fedlfp_contrastive_loss(safe_tokens_A, local_pt_A, global_prototypes_stack)
            cont_loss_A = c_loss.item()
            loss_A += 0.3 * c_loss #changed from 0.1 to 0.3
        loss_A.backward()
        torch.nn.utils.clip_grad_norm_(model_A.parameters(), 1.0)
        opt_A.step()

        # ================= CLIENT B =================
        model_B.train()
        sample_B = dataset_B[torch.randint(0, len(dataset_B), (1,)).item()]
        img_B, mask_B = sample_B["image"].unsqueeze(0).to(device), sample_B["mask"].unsqueeze(0).to(device)

        unique_ids_B = torch.unique(mask_B)
        real_id_B = int(unique_ids_B[unique_ids_B > 0].min().item()) if len(unique_ids_B[unique_ids_B > 0]) > 0 else 1
        bin_mask_B = (mask_B > 0).float()
        if bin_mask_B.dim() == 4: bin_mask_B = bin_mask_B.unsqueeze(1)

        opt_B.zero_grad()
        out_B = model_B.encode_support(img_B, bin_mask_B)
        model_B.memory_bank.update_episode(out_B["task_embeddings"], [[real_id_B]])
        
        logits_B = model_B(img_B, out_B["task_embeddings"])["logits"]
        loss_B = criterion(logits_B, bin_mask_B)

        with torch.no_grad():
            pred_B = torch.sigmoid(logits_B) > 0.5
            dice_B = (2.0 * (pred_B * bin_mask_B).sum() / (pred_B.sum() + bin_mask_B.sum() + 1e-6)).item()
            
            if iteration >= warmup_iters:
                mag_B = torch.abs(logits_B)
                if bin_mask_B.sum() > 0:
                    mean_mag_B = (mag_B * bin_mask_B).sum() / bin_mask_B.sum()
                else:
                    mean_mag_B = mag_B.mean()
                entropies_B[real_id_B].append(mean_mag_B.item())

        # if global_prototypes_stack is not None:
        #     safe_tokens_B = out_B["task_embeddings"].reshape(1, 9, 256)
        #     local_pt_B = model_B.memory_bank.storage[real_id_B]
        #     loss_B += 0.1 * fedlfp_contrastive_loss(safe_tokens_B, local_pt_B, global_prototypes_stack)
        cont_loss_B = 0.0
        if global_prototypes_stack is not None:
            safe_tokens_B = out_B["task_embeddings"].reshape(1, 9, 256)
            local_pt_B = model_B.memory_bank.storage[real_id_B]
            c_loss = fedlfp_contrastive_loss(safe_tokens_B, local_pt_B, global_prototypes_stack)
            cont_loss_B = c_loss.item()
            loss_B += 0.3 * c_loss #changed from 0.1 to 0.3
        loss_B.backward()
        torch.nn.utils.clip_grad_norm_(model_B.parameters(), 1.0)
        opt_B.step()

        # ================= SCHEDULERS & LOGGING =================
        sch_A.step()
        sch_B.step()

        # hist_A["loss"].append(loss_A.item()); hist_A["dice"].append(dice_A); hist_A["lr"].append(sch_A.get_last_lr()[0])
        # hist_B["loss"].append(loss_B.item()); hist_B["dice"].append(dice_B); hist_B["lr"].append(sch_B.get_last_lr()[0])
        hist_A["loss"].append(loss_A.item()); hist_A["dice"].append(dice_A); hist_A["lr"].append(sch_A.get_last_lr()[0])
        hist_B["loss"].append(loss_B.item()); hist_B["dice"].append(dice_B); hist_B["lr"].append(sch_B.get_last_lr()[0])
        
        # Append the new contrastive loss to the histories
        hist_A["contrastive_loss"].append(cont_loss_A)
        hist_B["contrastive_loss"].append(cont_loss_B)

        if (iteration + 1) % 10 == 0:
            print(f"Iter {iteration+1}/{iterations} | A Loss: {loss_A.item():.4f} Dice: {dice_A:.4f} | B Loss: {loss_B.item():.4f} Dice: {dice_B:.4f}")

        # ================= VALIDATION =================
        if (iteration + 1) % 500 == 0:
            val_loss_A, val_dice_A = validate_client(model_A, val_dataset_A, criterion, device)
            val_loss_B, val_dice_B = validate_client(model_B, val_dataset_B, criterion, device)
            
            print(f"\nVALIDATION @ ITER {iteration+1} -> A Dice: {val_dice_A:.4f} | B Dice: {val_dice_B:.4f}")
            
            if val_dice_A > best_val_dice_A: best_val_dice_A = val_dice_A
            if val_dice_B > best_val_dice_B: best_val_dice_B = val_dice_B

        # ================= SAVE CHECKPOINT =================
        # if (iteration + 1) in [600, 900, 1200, 1500, 1800, 2100, 2400, 2700]:
        #     save_checkpoint(cache_dir, iteration + 1, model_A, model_B, opt_A, opt_B, sch_A, sch_B,
        #                     hist_A, hist_B, entropies_A, entropies_B, weight_history, 
        #                     best_val_dice_A, best_val_dice_B, global_prototypes_stack)
        # ================= SAVE CHECKPOINT & METRICS =================
        # if (iteration + 1) in [600, 900, 1200, 1500, 1800, 2100, 2400, 2700, iterations]:
        if (iteration + 1) >= 600 and (iteration + 1) % 100 == 0:
            # 1. Save the PyTorch Checkpoint
            # Don't need a .pth for the absolute final step if you don't want it, or keep it.
            save_checkpoint(cache_dir, iteration + 1, model_A, model_B, opt_A, opt_B, sch_A, sch_B,
                                hist_A, hist_B, entropies_A, entropies_B, weight_history, 
                                best_val_dice_A, best_val_dice_B, global_prototypes_stack)
            
            # 2. OVERWRITE JSONS CONTINUOUSLY (ChatGPT Fix)
            print(f"📊 Updating JSON metric files at iteration {iteration+1}...")
            with open(output_dir / "server_history.json", "w") as f:
                json.dump(weight_history, f, indent=4)
                
            with open(output_dir / "client_A_metrics.json", "w") as f:
                json.dump({"iterations": [{"loss": l, "metric": d, "lr": lr, "contrastive_loss": cl} 
                                        for l, d, lr, cl in zip(hist_A["loss"], hist_A["dice"], hist_A["lr"], hist_A["contrastive_loss"])]}, f, indent=4)
                
            with open(output_dir / "client_B_metrics.json", "w") as f:
                json.dump({"iterations": [{"loss": l, "metric": d, "lr": lr, "contrastive_loss": cl} 
                                        for l, d, lr, cl in zip(hist_B["loss"], hist_B["dice"], hist_B["lr"], hist_B["contrastive_loss"])]}, f, indent=4)

    print("\n✅ TRAINING COMPLETE.")
    # ================= FINAL SAVES =================
    print("\nTRAINING COMPLETE. Saving final histories to JSON...")
        
    with open(output_dir / "server_history.json", "w") as f:
        json.dump(weight_history, f, indent=4)
            
    with open(output_dir / "client_A_metrics.json", "w") as f:
        json.dump({"iterations": [{"loss": l, "metric": d, "lr": lr, "contrastive_loss": cl} 
                                for l, d, lr, cl in zip(hist_A["loss"], hist_A["dice"], hist_A["lr"], hist_A["contrastive_loss"])]}, f, indent=4)
            
    with open(output_dir / "client_B_metrics.json", "w") as f:
        json.dump({"iterations": [{"loss": l, "metric": d, "lr": lr, "contrastive_loss": cl} 
                                for l, d, lr, cl in zip(hist_B["loss"], hist_B["dice"], hist_B["lr"], hist_B["contrastive_loss"])]}, f, indent=4)
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run FedLFP Pipeline")
    parser.add_argument("--resume_from", type=int, default=None, help="Iteration to resume from (e.g. 600, 900)")
    args = parser.parse_args()
    
    train_fedlfp_simulation(
        iterations=3000,
        warmup_iters=600,
        server_freq=300,
        resume_from=args.resume_from
    )