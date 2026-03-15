"""重新解析已保存的 traces，使用改进后的解析器重新计算准确率。"""

import json
import pandas as pd
from pathlib import Path
from agent_core import RCAAgent

TRACES_DIR = Path("results/traces")
DETAILED_CSV = Path("results/detailed_results.csv")
DATASET_PATH = "test_scenarios.json"


def main():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    gt_map = {}
    for s in dataset["scenarios"]:
        gt_map[s["scenario_id"]] = s["ground_truth"]

    df = pd.read_csv(DETAILED_CSV)
    corrections = 0

    for idx, row in df.iterrows():
        sid = row["scenario_id"]
        method = row["method"]
        trace_path = TRACES_DIR / f"s{sid}_{method}.txt"

        if not trace_path.exists():
            continue

        answer = trace_path.read_text(encoding="utf-8")
        prediction = RCAAgent.parse_prediction(answer)
        gt = gt_map[sid]
        correct = RCAAgent.check_accuracy(prediction, gt)

        if correct != row["correct"]:
            corrections += 1
            print(
                f"  S{sid}/{method}: {row['correct']} -> {correct}  "
                f"(loc: {row['predicted_location']} -> {prediction['predicted_location']})"
            )

        df.at[idx, "correct"] = correct
        df.at[idx, "predicted_location"] = str(prediction["predicted_location"])
        df.at[idx, "confidence"] = prediction["confidence"]

    print(f"\nCorrected {corrections} results")

    df.to_csv(DETAILED_CSV, index=False)

    from evaluator import Evaluator
    summary = Evaluator.compute_summary(df)
    Evaluator.print_summary(summary)


if __name__ == "__main__":
    main()
