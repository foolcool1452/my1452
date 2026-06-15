Exit code: 0
Wall time: 0.2 seconds
Output:
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "full_reproduction"


def main():
    rows = []
    for metrics_path in sorted(BASE.glob("*_*/run_*/fold_*/metrics.json")):
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        task = metrics_path.parents[2].name
        run = metrics_path.parents[1].name
        fold = metrics_path.parent.name
        rows.append({"task": task, "run": run, "fold": fold,
                     "best_loss": metrics["best_loss"], "best_pcc": metrics["best_pcc"]})

    grouped = {}
    for row in rows:
        grouped.setdefault(row["task"], []).append(row)
    summary = {}
    for task, task_rows in sorted(grouped.items()):
        losses = np.array([row["best_loss"] for row in task_rows], dtype=float)
        pccs = np.array([row["best_pcc"] for row in task_rows], dtype=float)
        summary[task] = {
            "completed_jobs": len(task_rows),
            "mean_best_loss": float(losses.mean()),
            "std_best_loss": float(losses.std(ddof=1)) if len(losses) > 1 else 0.0,
            "mean_best_pcc": float(pccs.mean()),
            "std_best_pcc": float(pccs.std(ddof=1)) if len(pccs) > 1 else 0.0,
        }
        print(task, summary[task])
    (BASE / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

