#!/usr/bin/env python3
"""
show_metrics.py - Terminal presentation helper for Delhi AQI Forecasting Project.
Reads outputs/metrics.csv and formats 4 clean, non-wrapping tables using tabulate
for all models across all 5 forecast horizons (Day +1 to Day +5).
"""

from pathlib import Path
import pandas as pd
from tabulate import tabulate

REPO_ROOT = Path(__file__).resolve().parent
METRICS_PATH = REPO_ROOT / "outputs" / "metrics.csv"

MODELS_ORDER = [
    ("Persistence", "Persistence"),
    ("Climatology", "Climatology"),
    ("Damped Anomaly Persistence", "Damped Base"),
    ("Ridge", "Ridge"),
    ("Random Forest", "Random Forest"),
    ("LightGBM", "LightGBM"),
]


def main():
    if not METRICS_PATH.exists():
        print(f"Error: Metrics file not found at {METRICS_PATH}")
        return

    df = pd.read_csv(METRICS_PATH)

    # Index by (model, horizon) for fast lookup
    lookup = {}
    for _, row in df.iterrows():
        lookup[(row["model"], int(row["horizon"]))] = row

    # ── TABLE 1: MEAN ABSOLUTE ERROR (MAE) ─────────────────────────────────────
    t1_rows = []
    for h in range(1, 6):
        maes = {
            col_name: lookup[(m_key, h)]["MAE"]
            for m_key, col_name in MODELS_ORDER
            if (m_key, h) in lookup
        }
        best_mae = min(maes.values()) if maes else None
        row = [f"Day +{h}"]
        for m_key, col_name in MODELS_ORDER:
            if col_name in maes:
                val = maes[col_name]
                s = f"{val:.2f}*" if best_mae is not None and abs(val - best_mae) < 1e-9 else f"{val:.2f}"
                row.append(s)
            else:
                row.append("N/A")
        t1_rows.append(row)

    t1_headers = ["Horizon"] + [col_name for _, col_name in MODELS_ORDER]

    print("\n=== TABLE 1: OVERALL ERROR (MAE) ===")
    print(tabulate(t1_rows, headers=t1_headers, tablefmt="github", stralign="right", disable_numparse=True))
    print("(* indicates lowest MAE / winning model for that horizon)")

    # ── TABLE 2: R-SQUARED (R²) ────────────────────────────────────────────────
    t2_rows = []
    for h in range(1, 6):
        r2s = {
            col_name: lookup[(m_key, h)]["R2"]
            for m_key, col_name in MODELS_ORDER
            if (m_key, h) in lookup
        }
        best_r2 = max(r2s.values()) if r2s else None
        row = [f"Day +{h}"]
        for m_key, col_name in MODELS_ORDER:
            if col_name in r2s:
                val = r2s[col_name]
                s = f"{val:.3f}*" if best_r2 is not None and abs(val - best_r2) < 1e-9 else f"{val:.3f}"
                row.append(s)
            else:
                row.append("N/A")
        t2_rows.append(row)

    t2_headers = ["Horizon"] + [col_name for _, col_name in MODELS_ORDER]

    print("\n=== TABLE 2: EXPLAINED VARIANCE (R²) ===")
    print(tabulate(t2_rows, headers=t2_headers, tablefmt="github", stralign="right", disable_numparse=True))
    print("(* indicates highest R² for that horizon)")

    # ── TABLE 3: RMSE AND SKILL VS BASELINE ────────────────────────────────────
    t3_rows = []
    for h in range(1, 6):
        rf = lookup.get(("Random Forest", h))
        lgb = lookup.get(("LightGBM", h))
        t3_rows.append([
            f"Day +{h}",
            f"{rf['RMSE']:.2f}" if rf is not None else "N/A",
            f"{lgb['RMSE']:.2f}" if lgb is not None else "N/A",
            f"{rf['skill_vs_best_baseline'] * 100:+.1f}%" if rf is not None else "N/A",
            f"{lgb['skill_vs_best_baseline'] * 100:+.1f}%" if lgb is not None else "N/A",
        ])

    t3_headers = ["Horizon", "RF RMSE", "LGBM RMSE", "RF Skill vs Base", "LGBM Skill vs Base"]

    print("\n=== TABLE 3: RMSE AND SKILL VS BASELINE ===")
    print(tabulate(t3_rows, headers=t3_headers, tablefmt="github", stralign="right"))

    # ── TABLE 4: CATEGORY ACCURACY ─────────────────────────────────────────────
    t4_rows = []
    for h in range(1, 6):
        rf = lookup.get(("Random Forest", h))
        lgb = lookup.get(("LightGBM", h))
        t4_rows.append([
            f"Day +{h}",
            f"{rf['accuracy'] * 100:.1f}%" if rf is not None else "N/A",
            f"{lgb['accuracy'] * 100:.1f}%" if lgb is not None else "N/A",
            f"{rf['within_one_category_accuracy'] * 100:.1f}%" if rf is not None else "N/A",
            f"{lgb['within_one_category_accuracy'] * 100:.1f}%" if lgb is not None else "N/A",
        ])

    t4_headers = [
        "Horizon",
        "RF Exact Acc",
        "LGBM Exact Acc",
        "RF Within-1 Acc",
        "LGBM Within-1 Acc",
    ]

    print("\n=== TABLE 4: CATEGORY ACCURACY ===")
    print(tabulate(t4_rows, headers=t4_headers, tablefmt="github", stralign="right", disable_numparse=True))

    # ── TABLE 5: HIGH-POLLUTION ALERT METRICS (AQI > 200) ──────────────────────
    t5_rows = []
    for h in range(1, 6):
        rf = lookup.get(("Random Forest", h))
        lgb = lookup.get(("LightGBM", h))
        t5_rows.append([
            f"Day +{h}",
            f"{rf['alert_recall'] * 100:.1f}%" if rf is not None else "N/A",
            f"{lgb['alert_recall'] * 100:.1f}%" if lgb is not None else "N/A",
            f"{rf['alert_precision'] * 100:.1f}%" if rf is not None else "N/A",
            f"{lgb['alert_precision'] * 100:.1f}%" if lgb is not None else "N/A",
        ])

    t5_headers = [
        "Horizon",
        "RF Alert Recall",
        "LGBM Alert Recall",
        "RF Alert Precision",
        "LGBM Alert Precision",
    ]

    print("\n=== TABLE 5: HIGH-POLLUTION ALERT METRICS (AQI > 200) ===")
    print(tabulate(t5_rows, headers=t5_headers, tablefmt="github", stralign="right", disable_numparse=True))
    print()


if __name__ == "__main__":
    main()
