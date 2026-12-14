import pandas as pd
import numpy as np
import argparse
import glob
import os
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
from scipy import stats
import warnings

def fleiss_kappa(ratings, n_categories):
    n_subjects, n_raters = ratings.shape
    p = np.zeros(n_categories)
    for j in range(n_categories):
        p[j] = (ratings == j).sum() / (n_subjects * n_raters)
    p_bar_i = np.zeros(n_subjects)
    for i in range(n_subjects):
        for j in range(n_categories):
            n_ij = (ratings[i, :] == j).sum()
            p_bar_i[i] += n_ij * (n_ij - 1)
        p_bar_i[i] /= (n_raters * (n_raters - 1))
    p_bar = p_bar_i.mean()
    p_e = (p ** 2).sum()
    if p_e == 1: return 1.0
    return (p_bar - p_e) / (1 - p_e)

def calculate_irr(annotation_files):
    if len(annotation_files) < 2:
        print("[Warning] Need at least 2 annotator files for IRR calculation.")
        return None
    print(f"Calculating IRR across {len(annotation_files)} annotators...")
    dfs = [pd.read_csv(f) for f in annotation_files]
    
    # Pre-calculate Consolidated Cognitive Load for each judge
    for df in dfs:
        df["State_Cognitive_Load"] = ((df["Brow Furrowing"] == 1) | (df["Lip Tightening"] == 1) | (df["Visible Frustration/Stress"] == 1)).astype(int)

    common_epochs = set(dfs[0]['epoch_idx'])
    for df in dfs[1:]:
        common_epochs = common_epochs.intersection(set(df['epoch_idx']))
    dfs = [df[df['epoch_idx'].isin(common_epochs)].sort_values('epoch_idx') for df in dfs]
    
    drop_cols = ["epoch_idx", "start_time", "end_time"]
    if "judge_id" in dfs[0].columns: drop_cols.append("judge_id")
    feature_cols = dfs[0].columns.drop(drop_cols)
    kappas = {}
    for col in feature_cols:
        ratings = np.column_stack([df[col].values for df in dfs])
        kappa = fleiss_kappa(ratings, 2)
        kappas[col] = kappa
        print(f"  {col:30s}: Kappa = {kappa:.3f}")
    return kappas

def generate_consensus(annotation_files):
    dfs = [pd.read_csv(f) for f in annotation_files]
    common_epochs = set(dfs[0]['epoch_idx'])
    for df in dfs[1:]:
        common_epochs = common_epochs.intersection(set(df['epoch_idx']))
    dfs = [df[df['epoch_idx'].isin(common_epochs)].sort_values('epoch_idx') for df in dfs]
    
    df_concat = pd.concat(dfs)
    drop_cols = ["epoch_idx", "start_time", "end_time"]
    if "judge_id" in dfs[0].columns: drop_cols.append("judge_id")
    feature_cols = dfs[0].columns.drop(drop_cols)
    
    consensus = df_concat.groupby(["epoch_idx", "start_time", "end_time"])[feature_cols].mean() > 0.5
    consensus = consensus.astype(int).reset_index()
    
    consensus["State_Distracted"] = ((consensus["Brief Off-Road"] == 1) | (consensus["Sustained Off-Road"] == 1) | (consensus["Holding Phone/Device"] == 1) | (consensus["Interacting with Infotainment"] == 1)).astype(int)
    consensus["State_Cognitive_Load"] = ((consensus["Brow Furrowing"] == 1) | (consensus["Lip Tightening"] == 1) | (consensus["Visible Frustration/Stress"] == 1)).astype(int)
    consensus["State_Vigilance_Dec"] = ((consensus["Prolonged Closure"] == 1) | (consensus["Head Droop/Nodding"] == 1) | (consensus["Hand on Face/Head"] == 1) | (consensus["Slouching/Poor Posture"] == 1)).astype(int)
    
    return consensus

def evaluate_ai_vs_human(consensus_df, individual_dfs, ai_dms_log, carla_log):
    print("\n--- Evaluating AI vs Ground Truth Consensus ---")
    
    ai_df = pd.read_csv(ai_dms_log)
    if 'timestamp' in ai_df.columns: ai_df = ai_df.rename(columns={'timestamp': 't'})
    carla_df = pd.read_csv(carla_log)
    t0 = carla_df['t'].min()
    
    ai_epochs = []
    for idx, row in consensus_df.iterrows():
        start_t = t0 + row['start_time']
        end_t = t0 + row['end_time']
        
        window = ai_df[(ai_df['t'] >= start_t) & (ai_df['t'] < end_t)]
        if window.empty: continue
            
        ai_distracted_prob = (window['yaw'].abs() > 20).mean()
        # ai_fatigue_prob represents the raw mean PERCLOS % (0-100)
        ai_fatigue_val = (window['perclos']).mean()
        
        epoch_data = {
            "epoch_idx": row['epoch_idx'],
            "ai_prob_distracted": ai_distracted_prob,
            "ai_prob_fatigue": ai_fatigue_val / 100.0,
            # Thresholds: Distracted if looking away > 20% of the time
            # Fatigued if PERCLOS > 12% (Industry standard for drowsiness)
            "ai_pred_distracted": int(ai_distracted_prob > 0.2),
            "ai_pred_fatigue": int(ai_fatigue_val > 12.0),
            "Consensus_distracted": row["State_Distracted"],
            "Consensus_fatigue": row["State_Vigilance_Dec"]
        }
        
        for df in individual_dfs:
            judge_name = df['judge_id'].iloc[0]
            judge_row = df[df['epoch_idx'] == row['epoch_idx']]
            if not judge_row.empty:
                j_row = judge_row.iloc[0]
                j_dist = int((j_row["Brief Off-Road"] == 1) | (j_row["Sustained Off-Road"] == 1) | (j_row["Holding Phone/Device"] == 1) | (j_row["Interacting with Infotainment"] == 1))
                j_fat = int((j_row["Prolonged Closure"] == 1) | (j_row["Head Droop/Nodding"] == 1) | (j_row["Hand on Face/Head"] == 1) | (j_row["Slouching/Poor Posture"] == 1))
                epoch_data[f"{judge_name}_distracted"] = j_dist
                epoch_data[f"{judge_name}_fatigue"] = j_fat
                
        ai_epochs.append(epoch_data)
        
    eval_df = pd.DataFrame(ai_epochs)
    if eval_df.empty:
        print("No overlapping data found.")
        return None
        
    def print_metrics(y_true, y_scores, label):
        y_pred = (y_scores > 0.5).astype(int)
        if y_true.sum() > 0 and (1 - y_true).sum() > 0:
            roc_auc = roc_auc_score(y_true, y_scores)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            print(f"  {label:25s} | F1: {f1:.3f} | ROC-AUC: {roc_auc:.3f}")
        else:
            print(f"  {label:25s} | Not enough variance in Ground Truth.")

    print("\n[Distraction Detection Metrics]")
    print_metrics(eval_df['Consensus_distracted'], eval_df['ai_prob_distracted'], "AI vs. Consensus GT")
    for df in individual_dfs:
        j_name = df['judge_id'].iloc[0]
        if f"{j_name}_distracted" in eval_df.columns:
            print_metrics(eval_df[f'{j_name}_distracted'], eval_df['ai_prob_distracted'], f"AI vs. {j_name}")

    print("\n[Fatigue Detection Metrics]")
    print_metrics(eval_df['Consensus_fatigue'], eval_df['ai_prob_fatigue'], "AI vs. Consensus GT")
    for df in individual_dfs:
        j_name = df['judge_id'].iloc[0]
        if f"{j_name}_fatigue" in eval_df.columns:
            print_metrics(eval_df[f'{j_name}_fatigue'], eval_df['ai_prob_fatigue'], f"AI vs. {j_name}")
            
    return eval_df

def plot_confusion_matrices(eval_df, judge_names):
    print("\n--- Generating Confusion Matrices ---")
    sources = ["Consensus"] + judge_names
    
    def plot_cm(ax, y_true, y_pred, title, state_name):
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False,
                    xticklabels=['Normal', state_name], yticklabels=['Normal', state_name],
                    annot_kws={"size": 16, "weight": "bold"})
        ax.set_title(title, fontweight='bold', pad=15)
        ax.set_xlabel('AI Predicted', fontweight='bold', labelpad=10)
        ax.set_ylabel('Human Ground Truth', fontweight='bold', labelpad=10)

    fig_combined, axes = plt.subplots(2, len(sources), figsize=(5.5 * len(sources), 11))
    for i, source in enumerate(sources):
        if f"{source}_distracted" in eval_df.columns:
            plot_cm(axes[0, i], eval_df[f"{source}_distracted"], eval_df["ai_pred_distracted"], f"{source} vs AI\n(Distraction)", "Distracted")
        if f"{source}_fatigue" in eval_df.columns:
            plot_cm(axes[1, i], eval_df[f"{source}_fatigue"], eval_df["ai_pred_fatigue"], f"{source} vs AI\n(Fatigue)", "Fatigued")

    plt.suptitle("Confusion Matrices: AI vs. Human Evaluators", fontsize=20, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig("logs/CM_combined.png", dpi=200, bbox_inches='tight')
    print("Saved Confusion Matrix (Combined).")

def analyze_and_plot_driving_performance(carla_log, dms_log, duration=None):
    print("\n--- Driving Performance & CTE Analysis ---")
    df_carla = pd.read_csv(carla_log)
    df_dms = pd.read_csv(dms_log)
    
    t0 = df_carla['t'].min()
    df_carla['time_sec'] = df_carla['t'] - t0
    df_dms['time_sec'] = df_dms.get('timestamp', df_dms.get('t', df_dms.index)) - t0

    df_carla['accel'] = df_carla['speed_kmh'].diff() / df_carla['time_sec'].diff()
    hw_data = df_carla[df_carla['time_sec'] > 240].copy()
    brake_time = 0
    avg_decel_ms2 = 0
    if not hw_data.empty:
        peak_idx = hw_data['accel'].idxmin()
        brake_time = df_carla.loc[peak_idx, 'time_sec']
        peak_accel = df_carla.loc[peak_idx, 'accel']
        
        if peak_accel < -50:
            event_data = hw_data[(hw_data['time_sec'] >= brake_time - 0.2) & (hw_data['time_sec'] <= brake_time + 1.0)]
            if len(event_data) > 1:
                v_start = event_data.iloc[0]['speed_kmh'] / 3.6
                v_end = event_data.iloc[-1]['speed_kmh'] / 3.6
                dt = event_data.iloc[-1]['time_sec'] - event_data.iloc[0]['time_sec']
                avg_decel_ms2 = (v_end - v_start) / dt if dt > 0 else 0
                
                # Robust check: If avg_decel is near 0, it's likely a logging spike (e.g. N-back marker)
                if avg_decel_ms2 < -2.0:
                    print(f"Emergency braking (Massive) detected at T={brake_time:.1f}s")
                    print(f"  -> Average Deceleration (1s window): {avg_decel_ms2:.2f} m/s^2")
                else:
                    print(f"Spike in deceleration detected at T={brake_time:.1f}s (accel={peak_accel:.1f}), but dismissed as logging artifact (avg decel={avg_decel_ms2:.2f}).")
            else:
                print(f"Massive braking detected at T={brake_time:.1f}s, but window too small.")
        else:
            print("No massive emergency braking event found in Monotony phase.")

    plot_limit = max(duration if duration else 0, brake_time + 5, df_carla['time_sec'].max())

    def assign_phase(t):
        if t < 120: return 'Baseline (Normal)'
        elif t < 240: return 'N-Back (Cog. Load)'
        else: return 'Highway (Monotony)'

    df_carla['Phase'] = df_carla['time_sec'].apply(assign_phase)
    df_carla['abs_cte'] = df_carla['cte_m'].abs()
    df_carla_clean = df_carla[df_carla['abs_cte'] < 1.2]

    base_cte = df_carla_clean[df_carla_clean['Phase'] == 'Baseline (Normal)']['abs_cte']
    nback_cte = df_carla_clean[df_carla_clean['Phase'] == 'N-Back (Cog. Load)']['abs_cte']
    hw_cte = df_carla_clean[df_carla_clean['Phase'] == 'Highway (Monotony)']['abs_cte']

    print(f"Baseline Mean |CTE|: {base_cte.mean():.4f}m")
    print(f"N-Back   Mean |CTE|: {nback_cte.mean():.4f}m")
    t_stat, p_val = stats.ttest_ind(base_cte.dropna(), nback_cte.dropna(), equal_var=False)
    print(f"Welch's T-Test (CTE): p={p_val:.4e}")

    def add_phases(ax):
        ax.axvspan(0, 120, color='lightgray', alpha=0.3, label='Baseline')
        ax.axvspan(120, 240, color='yellow', alpha=0.2, label='N-Back')
        ax.axvspan(240, plot_limit, color='orange', alpha=0.1, label='Monotony')
        ax.set_xlim(0, plot_limit)

    def plot_speed(ax):
        ax.plot(df_carla['time_sec'], df_carla['speed_kmh'], color='blue', linewidth=2)
        add_phases(ax)
        ax.set_ylabel('Speed (km/h)', fontweight='bold')
        ax.set_title('Vehicle Speed & Braking Event', fontweight='bold')
    
    def plot_cte(ax):
        ax.plot(df_carla['time_sec'], df_carla['abs_cte'], color='red', linewidth=1.5, alpha=0.8)
        add_phases(ax)
        ax.set_ylabel('|CTE| (m)', fontweight='bold')
        ax.set_title('Lane Weaving: Cross-Track Error', fontweight='bold')

    def plot_attention(ax):
        if 'attention' in df_dms.columns:
            ax.plot(df_dms['time_sec'], df_dms['attention'], color='green', linewidth=2)
        add_phases(ax)
        ax.set_ylabel('Attention Score', fontweight='bold')
        ax.set_title('AI Attention Score', fontweight='bold')

    def plot_fatigue(ax):
        if 'fatigue' in df_dms.columns:
            ax.plot(df_dms['time_sec'], df_dms['fatigue'], color='purple', linewidth=2)
        add_phases(ax)
        ax.set_ylabel('Fatigue Score', fontweight='bold')
        ax.set_title('AI Fatigue Score', fontweight='bold')

    def plot_boxplot(ax):
        bp = ax.boxplot([base_cte.dropna(), nback_cte.dropna(), hw_cte.dropna()], 
                         labels=['Baseline', 'N-Back', 'Monotony'], patch_artist=True)
        for patch, color in zip(bp['boxes'], ['lightgray', '#FFFACD', '#FFE4B5']):
            patch.set_facecolor(color)
        ax.set_ylabel('Absolute CTE (m)', fontweight='bold')
        ax.set_title('Lane Weaving Distribution by Phase', fontweight='bold')
        ax.text(0.02, 0.85, f"Baseline vs N-Back p-value: {p_val:.2e}", transform=ax.transAxes, 
                 bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))

    fig = plt.figure(figsize=(14, 18))
    gs = GridSpec(5, 1, height_ratios=[1, 1, 1, 1, 1.5], hspace=0.4)
    plot_speed(fig.add_subplot(gs[0]))
    plot_cte(fig.add_subplot(gs[1]))
    plot_attention(fig.add_subplot(gs[2]))
    plot_fatigue(fig.add_subplot(gs[3]))
    plot_boxplot(fig.add_subplot(gs[4]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        plt.tight_layout()
    plt.savefig('logs/experiment_results_clear.png', dpi=150)

    fig_indiv, ax_indiv = plt.subplots(figsize=(10, 5))
    plot_speed(ax_indiv); plt.tight_layout(); plt.savefig('logs/driving_indiv_speed.png', dpi=200); plt.close(fig_indiv)
    fig_indiv, ax_indiv = plt.subplots(figsize=(10, 5))
    plot_cte(ax_indiv); plt.tight_layout(); plt.savefig('logs/driving_indiv_cte.png', dpi=200); plt.close(fig_indiv)
    fig_indiv, ax_indiv = plt.subplots(figsize=(10, 5))
    plot_attention(ax_indiv); plt.tight_layout(); plt.savefig('logs/driving_indiv_attention.png', dpi=200); plt.close(fig_indiv)
    fig_indiv, ax_indiv = plt.subplots(figsize=(10, 5))
    plot_fatigue(ax_indiv); plt.tight_layout(); plt.savefig('logs/driving_indiv_fatigue.png', dpi=200); plt.close(fig_indiv)
    fig_indiv, ax_indiv = plt.subplots(figsize=(8, 6))
    plot_boxplot(ax_indiv); plt.tight_layout(); plt.savefig('logs/driving_indiv_boxplot.png', dpi=200); plt.close(fig_indiv)

    print("Saved Driving Performance Plots (Combined + 5 Individual).")

def analyze_and_plot_talking_mar(consensus_df, ai_dms_log, carla_log, duration=None):
    if 'Talking/Vocalizing' not in consensus_df.columns: return
    print("\n--- MAR Fluctuation vs Talking Analysis ---")
    df_dms = pd.read_csv(ai_dms_log)
    df_carla = pd.read_csv(carla_log)
    t0 = df_carla['t'].min()
    df_dms['time_sec'] = df_dms.get('timestamp', df_dms.get('t', df_dms.index)) - t0
    
    consensus_df['is_talking'] = consensus_df['Talking/Vocalizing'] == 1

    def get_epoch_talking(t):
        mask = (consensus_df['start_time'] <= t) & (consensus_df['end_time'] > t)
        if mask.any(): return consensus_df.loc[mask, 'is_talking'].values[0]
        return False
    def get_epoch_idx(t):
        mask = (consensus_df['start_time'] <= t) & (consensus_df['end_time'] > t)
        if mask.any(): return consensus_df.loc[mask, 'epoch_idx'].values[0]
        return np.nan

    df_dms['epoch_idx'] = df_dms['time_sec'].apply(get_epoch_idx)
    df_dms['is_talking_gt'] = df_dms['time_sec'].apply(get_epoch_talking)
    epoch_stats = df_dms.dropna(subset=['epoch_idx']).groupby('epoch_idx').agg(
        mar_std=('mar', 'std'), is_talking_gt=('is_talking_gt', 'first')
    ).reset_index()
    epoch_stats['Human Annotation'] = epoch_stats['is_talking_gt'].map({True: 'Talking', False: 'Silent'})
    talking_std = epoch_stats[epoch_stats['is_talking_gt'] == True]['mar_std'].dropna()
    silent_std = epoch_stats[epoch_stats['is_talking_gt'] == False]['mar_std'].dropna()

    if len(talking_std) > 0 and len(silent_std) > 0:
        t_stat, p_val = stats.ttest_ind(talking_std, silent_std, equal_var=False)
        sig_text = f"p = {p_val:.2e}"
    else:
        sig_text = "Not enough data"

    def plot_mar_timeline(ax):
        sns.lineplot(data=df_dms, x='time_sec', y='mar', color='#2c7bb6', ax=ax, label="MAR")
        added = False
        for _, row in consensus_df[consensus_df['is_talking']].iterrows():
            ax.axvspan(row['start_time'], row['end_time'], color='#d7191c', alpha=0.15, label='Talking GT' if not added else "")
            added = True
        ax.set_title("Mouth Aspect Ratio vs. Human Annotated 'Talking'", fontweight='bold')
        ax.legend(loc='upper right')
        if duration: ax.set_xlim(0, duration)
        
    def plot_mar_violins(ax):
        sns.violinplot(data=epoch_stats, x='Human Annotation', y='mar_std', ax=ax, inner="quartile", palette="Greys", hue='Human Annotation', legend=False)
        sns.stripplot(data=epoch_stats, x='Human Annotation', y='mar_std', ax=ax, color='black', alpha=0.5, jitter=True)
        ax.set_title("Distribution of Mouth Fluctuations (MAR StdDev)", fontweight='bold')
        ax.text(0.5, 0.9, sig_text, transform=ax.transAxes, ha='center', bbox=dict(facecolor='white', alpha=0.9))

    fig, axes = plt.subplots(2, 1, figsize=(14, 11), gridspec_kw={'height_ratios': [1.5, 1]}, constrained_layout=True)
    plot_mar_timeline(axes[0]); plot_mar_violins(axes[1]); sns.despine(fig)
    plt.savefig('logs/talking_mar_analysis.png', dpi=200)

    fig_indiv, ax_indiv = plt.subplots(figsize=(12, 5))
    plot_mar_timeline(ax_indiv); plt.tight_layout(); sns.despine(fig_indiv); plt.savefig('logs/talking_indiv_timeline.png', dpi=200); plt.close(fig_indiv)
    fig_indiv, ax_indiv = plt.subplots(figsize=(8, 6))
    plot_mar_violins(ax_indiv); plt.tight_layout(); sns.despine(fig_indiv); plt.savefig('logs/talking_indiv_distribution.png', dpi=200); plt.close(fig_indiv)
    print("Saved Talking/MAR Plots (Combined + 2 Individual).")

def analyze_nback_performance(nback_log):
    if not nback_log or not os.path.exists(nback_log):
        print("\n[Warning] N-Back log not found.")
        return
    print("\n--- N-Back Cognitive Load Performance ---")
    df_nback = pd.read_csv(nback_log)
    hits = len(df_nback[df_nback['result'] == 'HIT'])
    misses = len(df_nback[df_nback['result'] == 'MISS'])
    accuracy = (hits / (hits + misses) * 100) if (hits + misses) > 0 else 0
    print(f"  Accuracy (Hit Rate): {accuracy:.1f}%")
    fig, ax = plt.subplots(figsize=(12, 4))
    colors = {'HIT': 'green', 'MISS': 'red', 'FALSE_ALARM': 'orange', 'CORRECT_REJECTION': 'gray'}
    for res in df_nback['result'].unique():
        subset = df_nback[df_nback['result'] == res]
        ax.scatter(subset['t_offset'], [1]*len(subset), color=colors.get(res, 'black'), label=res, s=100)
    ax.set_title("N-Back Task Response Timeline", fontweight='bold'); ax.set_xlabel("Time (s)"); ax.set_yticks([]); ax.legend(loc='upper right', bbox_to_anchor=(1.15, 1))
    plt.tight_layout(); plt.savefig('logs/nback_performance_timeline.png', dpi=200)
    print("Saved: logs/nback_performance_timeline.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--anno_files', nargs='+', help='Explicit list of annotation CSV files')
    parser.add_argument('--annotations_dir', type=str, help='Directory containing annotation CSVs')
    parser.add_argument('--ai_log', type=str, help='Path to AI DMS log')
    parser.add_argument('--carla_log', type=str, help='Path to CARLA telemetry log')
    parser.add_argument('--nback_log', type=str, help='Path to N-Back results CSV')
    args = parser.parse_args()

    if not any(vars(args).values()):
        print("\n" + "="*50 + "\n  INTERACTIVE EVALUATION PIPELINE\n" + "="*50)
        num_judges = int(input("How many judges annotated this session? ") or "3")
        args.anno_files = [input(f"  Path for Judge {i+1} annotation CSV: ").strip().strip('"') for i in range(num_judges)]
        args.nback_log = input("Path for N-Back results CSV: ").strip().strip('"')
        args.ai_log = input("Path for AI DMS log CSV: ").strip().strip('"')
        args.carla_log = input("Path for CARLA telemetry log CSV: ").strip().strip('"')

    sns.set_theme(style="white", context="talk", font_scale=0.9)
    anno_files = args.anno_files or glob.glob(os.path.join(args.annotations_dir, "*annotation.csv") if args.annotations_dir else "logs/*annotation.csv")

    if anno_files:
        kappas = calculate_irr(anno_files); consensus = generate_consensus(anno_files)
        individual_dfs = [pd.read_csv(f) for f in anno_files]; judge_names = [df['judge_id'].iloc[0] for df in individual_dfs]
        if args.ai_log and args.carla_log and os.path.exists(args.ai_log) and os.path.exists(args.carla_log):
            carla_df = pd.read_csv(args.carla_log)
            real_duration = carla_df['t'].max() - carla_df['t'].min()
            video_duration = consensus['end_time'].max()
            stretch_factor = real_duration / video_duration
            print(f"[Sync] Real Duration: {real_duration:.1f}s | Video Duration: {video_duration:.1f}s")
            print(f"[Sync] Applying Time-Stretch Factor: {stretch_factor:.3f}x to human annotations")
            
            consensus['start_time'] *= stretch_factor
            consensus['end_time'] *= stretch_factor
            experiment_duration = consensus['end_time'].max()

            eval_df = evaluate_ai_vs_human(consensus, individual_dfs, args.ai_log, args.carla_log)
            if eval_df is not None: plot_confusion_matrices(eval_df, judge_names)
            analyze_and_plot_driving_performance(args.carla_log, args.ai_log, duration=experiment_duration)
            analyze_and_plot_talking_mar(consensus, args.ai_log, args.carla_log, duration=experiment_duration)
            analyze_nback_performance(args.nback_log)
            print("\n==================================================\nPIPELINE COMPLETE. ALL ANALYSES EXPORTED.\n==================================================\n")
            plt.show() 
        else: print("[Error] AI log or CARLA log not found.")
    else: print("[Error] No human annotation CSVs found.")
