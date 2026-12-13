"""Generate 4 publication-grade Pure-ML PNG figures for the GitHub README & walkthrough notebook."""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, TABLES_DIR, ensure_directories

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#EAEAEA",
        "grid.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "DejaVu Sans",
        "axes.titlesize": 12.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.3,
        "legend.frameon": False,
        "legend.fontsize": 9.2,
    }
)

NAVY = "#1B365D"
TEAL = "#008080"
CORAL = "#D94F3D"
AMBER = "#E08E2B"
SLATE = "#5C6B73"


def plot_fig1_jump_escalation_and_risk() -> None:
    """Plot the domain-engineered Jump Escalation Ratio inverted-U + jump-size risk cliff."""
    esc = pd.read_csv(TABLES_DIR / "jump_escalation_curve.csv")
    jmp = pd.read_csv(TABLES_DIR / "attempt3_jump_risk_curve.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=300, sharey=True)
    fig.suptitle(
        "Domain Feature Discovery: Non-Linear Jump Risk Across 3.54M Attempts",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    colors = {"Squat": NAVY, "Deadlift": TEAL, "Bench": CORAL}
    markers = {"Squat": "o", "Deadlift": "s", "Bench": "^"}

    # Panel A: Jump Escalation Ratio (Inverted-U)
    ax = axes[0]
    for lift in ["Squat", "Deadlift", "Bench"]:
        s = esc[esc["lift_type"] == lift].sort_values("pattern_order")
        ax.plot(s["jump_pattern"], s["make_rate"] * 100, marker=markers[lift], lw=2.5, ms=7, color=colors[lift], label=lift)
        for _, row in s.iterrows():
            po = int(row["pattern_order"])
            if po in (1, 2, 4):
                offset = 3.5 if lift == "Squat" else (-5.5 if lift in ("Bench", "Deadlift") else 3.2)
                ax.text(
                    row["jump_pattern"],
                    row["make_rate"] * 100 + offset,
                    f"{row['make_rate']*100:.1f}%",
                    ha="center",
                    fontsize=8.3,
                    fontweight="bold",
                    color=colors[lift],
                )
    ax.axhline(50, color=SLATE, ls=":", lw=1.2)
    ax.set_title("A. Jump Escalation Ratio (Att 2→3 ÷ Att 1→2)\nNon-Linear Inverted-U Favors Tree Models")
    ax.set_xlabel("Jump Pattern (After Making Attempt 2)")
    ax.set_ylabel("Empirical 3rd-Attempt Make Rate (%)")
    ax.tick_params(axis="x", rotation=16)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_ylim(25, 85)
    ax.legend(loc="lower left")

    # Panel B: Recovery after Missing Attempt 2
    ax = axes[1]
    sub = jmp[jmp["att2_made"] == 0]
    for lift in ["Squat", "Deadlift", "Bench"]:
        s = sub[(sub["lift_type"] == lift) & (sub["n_attempts"] >= 500)].sort_values("bucket_order")
        ax.plot(s["jump_bucket"], s["make_rate"] * 100, marker=markers[lift], lw=2.5, ms=7, color=colors[lift], label=lift)
        for _, row in s.iterrows():
            b_ord = int(row["bucket_order"])
            if b_ord in (0, 3, 5):
                offset = 3.6 if lift == "Squat" else (3.4 if lift == "Deadlift" else -5.6)
                ax.text(
                    row["jump_bucket"],
                    row["make_rate"] * 100 + offset,
                    f"{row['make_rate']*100:.0f}%",
                    ha="center",
                    fontsize=8.3,
                    fontweight="bold",
                    color=colors[lift],
                )
    ax.axhline(50, color=SLATE, ls=":", lw=1.2)
    ax.set_title("B. Recovery Penalty After MISSING Attempt 2\nRepeating Same Weight Fails 65% on Bench/Deadlift")
    ax.set_xlabel("Attempt 2 → Attempt 3 Weight Jump (%)")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(loc="upper right")

    plt.tight_layout(rect=[0, 0.02, 1, 0.92])
    plt.savefig(FIGURES_DIR / "fig1_jump_escalation_and_risk.png", dpi=300)
    plt.close(fig)


def plot_fig2_roc_and_confusion_matrix() -> None:
    """Plot Holdout ROC curves across all 4 models + LightGBM normalized confusion matrix."""
    roc_df = pd.read_csv(TABLES_DIR / "roc_curves_holdout.csv")
    bench = pd.read_csv(TABLES_DIR / "model_benchmark.csv").set_index("model")
    cm_df = pd.read_csv(TABLES_DIR / "confusion_matrix_holdout.csv", index_col=0)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)
    fig.suptitle(
        "ML Classification Diagnostics on Unseen 2024–2026 Holdout (1.20M Attempts)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: ROC Curves
    ax = axes[0]
    ax.plot([0, 1], [0, 1], ls="--", color="#AAAAAA", lw=1.1, label="Random Guess (0.500)")
    styles = [
        ("Naive Prior", "1_Naive_Lift_Prior", SLATE, ":"),
        ("Logistic Regression", "2_Logistic_Regression", AMBER, "-."),
        ("Random Forest", "3_Random_Forest", TEAL, "--"),
        ("LightGBM", "4_LightGBM_Full", NAVY, "-"),
    ]
    for label, key, color, ls in styles:
        s = roc_df[roc_df["model"] == label]
        auc_v = bench.loc[key, "test_roc_auc"]
        ax.plot(s["fpr"], s["tpr"], color=color, ls=ls, lw=2.3, label=f"{label} (AUC = {auc_v:.4f})")
    ax.set_title("A. Holdout ROC Curves (Simple Baseline → LightGBM)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")

    # Panel B: Confusion Matrix Heatmap (normalized by row + raw counts)
    ax = axes[1]
    cm = cm_df.to_numpy()
    row_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
    im = ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100)
    ax.grid(False)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Miss (0)", "Predicted Make (1)"], fontsize=10)
    ax.set_yticklabels(["Actual Miss (0)", "Actual Make (1)"], fontsize=10)
    ax.set_title("B. LightGBM Holdout Confusion Matrix (Threshold = 0.50)")

    for i in range(2):
        for j in range(2):
            txt_color = "white" if row_pct[i, j] > 55 else "#111111"
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}\n({row_pct[i, j]:.1f}%)",
                ha="center",
                va="center",
                fontsize=11.5,
                fontweight="bold",
                color=txt_color,
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row Share (%)", fontsize=9.5)

    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    plt.savefig(FIGURES_DIR / "fig2_roc_and_confusion_matrix.png", dpi=300)
    plt.close(fig)


def plot_fig3_ml_benchmark_and_calibration() -> None:
    bench = pd.read_csv(TABLES_DIR / "model_benchmark.csv")
    cal = pd.read_csv(TABLES_DIR / "calibration_curve.csv")
    slices = pd.read_csv(TABLES_DIR / "test_slice_metrics.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)
    fig.suptitle(
        "Out-of-Time Holdout Evaluation & Probability Calibration (2024–2026)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    ax = axes[0]
    clean_names = {
        "1_Naive_Lift_Prior": "Naive Lift Prior\n(Baseline)",
        "2_Logistic_Regression": "Logistic Regression\n(Linear ML)",
        "3_Random_Forest": "Random Forest\n(250k sample)",
        "4_LightGBM_Full": "LightGBM\n(Full 1.92M Train)",
    }
    labels = [clean_names[m] for m in bench["model"]]
    aucs = bench["test_roc_auc"].to_list()
    dl_row = slices[slices["slice"] == "Deadlift 3rd Attempts"].iloc[0]
    au_row = slices[slices["slice"] == "Australia Holdout (2024-2026)"].iloc[0]
    labels.extend(["LightGBM:\nAustralia Holdout", "LightGBM:\nDeadlift 3rd Att."])
    aucs.extend([float(au_row["roc_auc"]), float(dl_row["roc_auc"])])

    bar_colors = [SLATE, AMBER, TEAL, NAVY, CORAL, "#2E7D32"]
    bars = ax.barh(labels[::-1], aucs[::-1], color=bar_colors[::-1], height=0.58)
    ax.set_xlim(0.50, max(aucs) + 0.075)
    ax.set_xlabel("Holdout Test ROC-AUC (Higher is Better)")
    ax.set_title("A. Model Progression & Subgroup Performance")
    for bar, val in zip(bars, aucs[::-1]):
        ax.text(val + 0.004, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontweight="bold", fontsize=9.3)

    ax = axes[1]
    ax.plot([0, 1], [0, 1], ls="--", color=SLATE, lw=1.3, label="Perfect Calibration (45°)")
    for m_label, color, marker in [("Logistic Regression", AMBER, "s"), ("LightGBM", NAVY, "o")]:
        sub = cal[cal["model"] == m_label]
        ax.plot(sub["mean_pred_prob"], sub["empirical_make_rate"], marker=marker, lw=2.4, ms=6.5, color=color, label=m_label)
    ax.set_title("B. Probability Calibration (10 Quantile Bins)")
    ax.set_xlabel("Mean Predicted Make Probability")
    ax.set_ylabel("Observed Empirical Make Rate")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0.05, 0.95)
    ax.legend(loc="upper left")

    brier_lgb = bench.loc[bench["model"] == "4_LightGBM_Full", "test_brier_score"].iloc[0]
    brier_lr = bench.loc[bench["model"] == "2_Logistic_Regression", "test_brier_score"].iloc[0]
    ax.text(
        0.54,
        0.16,
        f"Test Brier Score (lower = better):\n• LightGBM: {brier_lgb:.4f}\n• Logistic Reg: {brier_lr:.4f}",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F7F9FA", ec="#CCCCCC"),
    )

    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    plt.savefig(FIGURES_DIR / "fig3_ml_benchmark_and_calibration.png", dpi=300)
    plt.close(fig)


def plot_fig4_shap_and_attempt_ev() -> None:
    shap_df = pd.read_csv(TABLES_DIR / "shap_feature_importance.csv").head(10)
    ev_df = pd.read_csv(TABLES_DIR / "attempt_risk_matrix.csv")

    pretty_names = {
        "jump_2_to_3_pct": "Jump % (Attempt 2 -> 3)",
        "att2_made": "Made Attempt 2 (0/1)",
        "jump_2_to_3_kg": "Jump kg (Attempt 2 -> 3)",
        "lift_type": "Lift Type (S / B / D)",
        "att3_vs_prior_pr_pct": "Attempt 3 vs. Prior Career PR (%)",
        "prior_meet_misses": "Cumulative Earlier Meet Misses",
        "jump_1_to_3_pct": "Total Jump % (Attempt 1 -> 3)",
        "jump_1_to_2_pct": "Jump % (Attempt 1 -> 2)",
        "jump_escalation_ratio": "Jump Escalation Ratio (2->3 ÷ 1->2)",
        "is_escalating_jump": "Escalating Jump Flag (2->3 > 1->2)",
        "prior_lifts_completed": "Meet Stage (Squat / Bench / Deadlift)",
        "is_repeat_weight": "Repeat Weight Flag",
        "att3_to_bw_ratio": "Attempt 3 / Bodyweight Ratio",
        "att3_kg": "Attempt 3 Weight (kg)",
        "att2_kg": "Attempt 2 Weight (kg)",
        "att1_kg": "Attempt 1 Weight (kg)",
        "prior_lift3_make_rate": "Historical 3rd-Attempt Make Rate",
        "prior_meets_count": "Prior Meets Completed",
        "equipment_group": "Equipment (Raw / Wraps / Equipped)",
        "sex": "Sex (M / F)",
        "age": "Lifter Age",
        "bodyweight_kg": "Bodyweight (kg)",
        "days_since_last_meet": "Days Since Last Meet",
        "att1_made": "Made Attempt 1 (0/1)",
        "is_tested": "Drug-Tested Federation",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.8), dpi=300)
    fig.suptitle(
        "Model Explainability (Exact TreeSHAP) & Expected-Value Attempt Selection",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    ax = axes[0]
    labels = [pretty_names.get(f, f) for f in shap_df["feature"]][::-1]
    vals = shap_df["mean_abs_shap"].to_numpy()[::-1]
    colors = [NAVY if i >= len(vals) - 3 else TEAL for i in range(len(vals))]
    bars = ax.barh(labels, vals, color=colors, height=0.62)
    ax.set_xlabel("Mean |SHAP Value| (Impact on Log-Odds of Success)")
    ax.set_title("A. Top 10 Feature Drivers (25k Holdout Sample)")
    ax.set_xlim(0, vals.max() * 1.18)
    for bar, v in zip(bars, vals):
        ax.text(v + 0.008, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.8)

    ax = axes[1]
    sub = ev_df[(ev_df["archetype"] == "Male 83kg Raw") & (ev_df["att2_made"] == 1)].copy()
    sub["expected_kg_gain"] = (sub["att3_kg"] - sub["att2_kg"]) * sub["pred_make_prob"]

    lift_colors = {"Squat": NAVY, "Deadlift": TEAL, "Bench": CORAL}
    ann_offsets = {
        "Deadlift": (-1.7, 0.7),
        "Squat": (-0.6, 0.75),
        "Bench": (0.2, 0.65),
    }
    for lift in ["Squat", "Deadlift", "Bench"]:
        s = sub[sub["lift_type"] == lift].sort_values("jump_2_to_3_pct")
        ax.plot(
            s["jump_2_to_3_pct"] * 100,
            s["expected_kg_gain"],
            marker="o",
            lw=2.4,
            color=lift_colors[lift],
            label=f"{lift} (Att2={s['att2_kg'].iloc[0]:.0f}kg)",
        )
        best_idx = s["expected_kg_gain"].idxmax()
        best = s.loc[best_idx]
        ax.scatter(
            [best["jump_2_to_3_pct"] * 100],
            [best["expected_kg_gain"]],
            s=95,
            color=lift_colors[lift],
            zorder=5,
            edgecolor="white",
            lw=1.3,
        )
        dx, dy = ann_offsets[lift]
        ax.annotate(
            f"Peak: +{best['jump_2_to_3_pct']*100:.1f}%\n({best['pred_make_prob']*100:.0f}% make)",
            xy=(best["jump_2_to_3_pct"] * 100, best["expected_kg_gain"]),
            xytext=(best["jump_2_to_3_pct"] * 100 + dx, best["expected_kg_gain"] + dy),
            arrowprops=dict(arrowstyle="->", color=lift_colors[lift], lw=0.9),
            fontsize=8.3,
            fontweight="bold",
            color=lift_colors[lift],
        )

    ax.set_title("B. Expected-Value Optimal Jump (83kg AU Raw Male)")
    ax.set_xlabel("Attempt 2 -> Attempt 3 Jump (%)")
    ax.set_ylabel("Expected Total Added = P(Make) × Jump (kg)")
    ax.set_ylim(0.5, 10.9)
    ax.set_xlim(1.0, 13.5)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    ax.legend(loc="lower right")

    plt.tight_layout(rect=[0, 0.02, 1, 0.93], w_pad=2.5)
    plt.savefig(FIGURES_DIR / "fig4_shap_and_attempt_ev.png", dpi=300)
    plt.close(fig)


def generate_all_figures() -> None:
    ensure_directories()
    # Clean up old filename if present
    old_fig2 = FIGURES_DIR / "fig2_jump_risk_curve.png"
    if old_fig2.exists():
        old_fig2.unlink()
    plot_fig1_jump_escalation_and_risk()
    plot_fig2_roc_and_confusion_matrix()
    plot_fig3_ml_benchmark_and_calibration()
    plot_fig4_shap_and_attempt_ev()
    print(f"[plots] Generated 4 Pure-ML figures in {FIGURES_DIR}")


if __name__ == "__main__":
    generate_all_figures()
