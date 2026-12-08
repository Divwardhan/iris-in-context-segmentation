import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict

def smooth(y, box_pts=10):
    box = np.ones(box_pts)/box_pts
    return np.convolve(y, box, mode='same')

def plot_advanced_metrics(output_dir):
    out_path = Path(output_dir)
    plots_dir = out_path / "research_plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Load Data
    try:
        with open(out_path / "server_history.json", "r") as f:
            server_history = json.load(f)
        with open(out_path / "client_A_metrics.json", "r") as f:
            hist_A = json.load(f)["iterations"]
        with open(out_path / "client_B_metrics.json", "r") as f:
            hist_B = json.load(f)["iterations"]
    except Exception as e:
        print(f"Error loading JSONs: {e}. Are you pointing to the right directory?")
        return

    # Extract standard metrics
    loss_A, dice_A, lr_A, closs_A = [], [], [], []
    for step in hist_A:
        loss_A.append(step["loss"]); dice_A.append(step["metric"]); lr_A.append(step["lr"]); closs_A.append(step.get("contrastive_loss", 0.0))
        
    loss_B, dice_B, lr_B, closs_B = [], [], [], []
    for step in hist_B:
        loss_B.append(step["loss"]); dice_B.append(step["metric"]); lr_B.append(step["lr"]); closs_B.append(step.get("contrastive_loss", 0.0))

    iters = range(len(loss_A))

    # --- PLOTS 1-5 & 11: STANDARD METRICS ---
    fig, axs = plt.subplots(3, 2, figsize=(16, 12))
    
    axs[0,0].plot(iters, loss_A, label='Client A', alpha=0.7)
    axs[0,0].plot(iters, loss_B, label='Client B', alpha=0.7)
    axs[0,0].set_title('Plot 1: Training Loss')
    axs[0,0].legend()

    axs[0,1].plot(iters, smooth(dice_A), label='Client A (Smooth)', alpha=0.9)
    axs[0,1].plot(iters, smooth(dice_B), label='Client B (Smooth)', alpha=0.9)
    axs[0,1].set_title('Plot 3: Training Dice')
    axs[0,1].legend()
    
    axs[1,0].plot(iters, lr_A, label='LR Schedule', color='green')
    axs[1,0].set_title('Plot 5: Learning Rate')
    
    axs[1,1].plot(iters, smooth(closs_A), label='Client A L_gp', alpha=0.7)
    axs[1,1].plot(iters, smooth(closs_B), label='Client B L_gp', alpha=0.7)
    axs[1,1].set_title('Plot 11: Contrastive Loss (L_gp)')
    axs[1,1].legend()

    plt.tight_layout()
    plt.savefig(plots_dir / "standard_metrics_dashboard.png", dpi=300)
    plt.close()

    # --- PLOTS 6-8: FEDERATION METRICS ---
    server_rounds = [entry["iteration"] for entry in server_history]
    
    # Dictionaries to hold series data: key = "Client_ClassID"
    lw_data, s_data, drift_data, sim_data, dist_data = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    
    for entry in server_history:
        for client in ["A", "B"]:
            for cid, metrics in entry[client].items():
                key = f"Client{client}_ID{cid}"
                lw_data[key].append(metrics["lw"])
                s_data[key].append(metrics["s"])
                drift_data[key].append(metrics["drift"])
                sim_data[key].append(metrics["sim_to_global"])
                dist_data[key].append(metrics["dist_to_global"])

    fig, axs = plt.subplots(3, 2, figsize=(16, 16))
    
    for key in lw_data: axs[0,0].plot(server_rounds, lw_data[key], marker='o', label=key)
    axs[0,0].set_title("Plot 6: LW Evolution"); axs[0,0].legend()
    
    for key in s_data: axs[0,1].plot(server_rounds, s_data[key], marker='o', label=key)
    axs[0,1].set_title("Plot 7: Confidence (S) Evolution"); axs[0,1].legend()
    
    for key in dist_data: axs[1,0].plot(server_rounds, dist_data[key], marker='s', label=key)
    axs[1,0].set_title("Plot 8: Distance to Global Prototype (||LP - GP||)"); axs[1,0].legend()
    
    for key in drift_data: axs[1,1].plot(server_rounds, drift_data[key], marker='^', label=key)
    axs[1,1].set_title("Plot 7b: Prototype Drift (||LP_t - LP_t-1||)"); axs[1,1].legend()
    
    for key in sim_data: axs[2,0].plot(server_rounds, sim_data[key], marker='d', label=key)
    axs[2,0].set_title("Plot 8b: Federation Influence (Cosine Sim LP<->GP)"); axs[2,0].legend()

    plt.tight_layout()
    plt.savefig(plots_dir / "federation_metrics_dashboard.png", dpi=300)
    plt.close()

    # --- TXT REPORT GENERATION (UPGRADED & INDENTATION FIXED) ---
    avg_sim_start = np.mean([sim_data[k][0] for k in sim_data])
    avg_sim_end = np.mean([sim_data[k][-1] for k in sim_data])
    
    avg_drift = np.mean([np.mean(drift_data[k]) for k in drift_data])
    avg_dist = np.mean([np.mean(dist_data[k]) for k in dist_data])
    
    mean_s_A = np.mean([np.mean(s_data[k]) for k in s_data if "ClientA" in k])
    mean_s_B = np.mean([np.mean(s_data[k]) for k in s_data if "ClientB" in k])

    report = f"""
========================================
FedLFP + HARSH RESEARCH SUMMARY REPORT
========================================

1. FEDERATION ALIGNMENT METRICS
----------------------------------------
Average LP<->GP Similarity (Round 1): {avg_sim_start:.4f}
Average LP<->GP Similarity (Final):   {avg_sim_end:.4f}
Similarity Improvement:               {avg_sim_end - avg_sim_start:+.4f}

2. STABILITY METRICS
----------------------------------------
Average Prototype Drift per round:    {avg_drift:.4f}
Average Distance to Global Centroid:  {avg_dist:.4f}

3. CONFIDENCE & WEIGHTING (S-Score)
----------------------------------------
Client A Average Confidence (S):      {mean_s_A:.4f}
Client B Average Confidence (S):      {mean_s_B:.4f}

4. CONCLUSION (AUTO-ANALYSIS)
----------------------------------------
"""
    if (avg_sim_end - avg_sim_start) > 0.1:
        report += "CONCLUSION: Federation Highly Beneficial. Prototypes successfully aligned to global consensus."
    elif (avg_sim_end - avg_sim_start) > 0.02:
        report += "CONCLUSION: Federation Weakly Beneficial. Minor alignment observed."
    else:
        report += "CONCLUSION: No Clear Effect. Contrastive loss may be overpowered by Segmentation loss, or tokens are unaligned."
        
    with open(plots_dir / "research_report.txt", "w", encoding="utf-8") as f:
        f.write(report)
        
    print(f"✅ Generated 10+ plots and TXT Report in {plots_dir}")

if __name__ == "__main__":
    plot_advanced_metrics("outputs/fedlfp_final")