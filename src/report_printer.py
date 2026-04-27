"""
report_printer.py — Pretty-print the evaluation report for your viva / project report
=======================================================================================
Run after train.py to get a human-readable comparison table.

Usage:
  python report_printer.py
"""

import os
import json

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
REPORT_PATH = os.path.join(BASE_DIR, "reports", "evaluation_report.json")
META_PATH   = os.path.join(BASE_DIR, "models", "model_meta.json")


def print_divider(char="─", width=62):
    print(char * width)


def fmt(v):
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def main():
    if not os.path.exists(REPORT_PATH):
        print("evaluation_report.json not found. Run train.py first.")
        return

    with open(REPORT_PATH) as f:
        report = json.load(f)
    with open(META_PATH) as f:
        meta = json.load(f)

    print()
    print_divider("═")
    print("  IDS MODEL EVALUATION REPORT")
    print(f"  Generated: {report['generated_at']}")
    print_divider("═")

    models = report["models"]
    metric_keys = ["accuracy", "precision", "recall", "f1_score",
                   "roc_auc", "true_positives", "false_positives",
                   "true_negatives", "false_negatives"]

    # Header
    col_w = 16
    header = f"  {'Metric':<22}" + "".join(f"{name:<{col_w}}" for name in models)
    print(header)
    print_divider()

    for key in metric_keys:
        row = f"  {key:<22}"
        for name in models:
            val = models[name].get(key, "N/A")
            row += f"{fmt(val):<{col_w}}"
        print(row)

    print_divider()
    best = meta["best_model"]
    print(f"  Best model (by F1): {best.upper()}")
    print_divider()

    # SHAP top features
    if meta.get("shap") and meta["shap"].get("top_10"):
        print()
        print("  TOP 10 FEATURES (SHAP mean |value|)")
        print_divider()
        for i, item in enumerate(meta["shap"]["top_10"], 1):
            bar_len = int(item["importance"] / meta["shap"]["top_10"][0]["importance"] * 30)
            bar = "█" * bar_len
            print(f"  {i:>2}. {item['feature']:<25} {item['importance']:.6f}  {bar}")
        print_divider()

    # Confusion matrices
    print()
    print("  CONFUSION MATRICES")
    for name, m in models.items():
        best_marker = " ← BEST" if name == best else ""
        print(f"\n  {name.upper()}{best_marker}")
        cm = m["confusion_matrix"]
        tn, fp = cm[0]
        fn, tp = cm[1]
        print(f"              Predicted Normal   Predicted Attack")
        print(f"  Actual Normal    TN={tn:<10}    FP={fp}")
        print(f"  Actual Attack    FN={fn:<10}    TP={tp}")

    print()
    print_divider("═")
    print("  IDS-SPECIFIC INTERPRETATION")
    print_divider()
    for name, m in models.items():
        fn = m["false_negatives"]
        fp = m["false_positives"]
        print(f"  {name}:")
        print(f"    Missed attacks (FN): {fn}  — these are undetected intrusions")
        print(f"    False alarms   (FP): {fp}  — these are unnecessary alerts")
    print_divider("═")
    print()


if __name__ == "__main__":
    main()
