import argparse
import csv
from pathlib import Path

import pandas as pd

from .db import list_events


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate emitted safety events")
    parser.add_argument("--ground-truth", default="data/ground_truth.csv")
    parser.add_argument("--db", default="events.db")
    parser.add_argument("--output", default="outputs/eval_results.csv")
    parser.add_argument("--tolerance", type=float, default=2.0)
    return parser


def evaluate(ground_truth_path: str, db_path: str, tolerance: float) -> dict:
    truth = pd.read_csv(ground_truth_path)
    events = pd.DataFrame(list_events(path=db_path))
    true_positives = 0
    false_positives = 0
    detection_delays = []

    if events.empty:
        false_negatives = len(truth)
    else:
        unmatched = set(truth.index)
        for _, event in events.iterrows():
            event_time = float(event.get("video_time_s") or 0.0)
            end_times = truth["end_s"].fillna(truth["start_s"]) if "end_s" in truth.columns else truth["start_s"]
            matches = truth[
                (truth["clip"] == event.get("source"))
                & (truth["event_type"] == event.get("event_type"))
                & (truth["zone_id"] == event.get("zone_id"))
                & (event_time >= truth["start_s"] - tolerance)
                & (event_time <= end_times + tolerance)
            ]
            unmatched_matches = matches[matches.index.isin(unmatched)]
            if not unmatched_matches.empty:
                index = unmatched_matches.index[0]
                true_positives += 1
                unmatched.remove(index)
                detection_delays.append(event_time - float(unmatched_matches.iloc[0]["start_s"]))
            else:
                false_positives += 1
        false_negatives = len(unmatched)

    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) else 0.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) else 0.0
    return {
        "tp": true_positives,
        "fp": false_positives,
        "fn": false_negatives,
        "precision": precision,
        "recall": recall,
        "mean_detection_delay_s": sum(detection_delays) / len(detection_delays) if detection_delays else None,
    }


def main() -> None:
    args = build_parser().parse_args()
    if not Path(args.ground_truth).exists():
        raise FileNotFoundError(f"Ground truth does not exist: {args.ground_truth}")
    result = evaluate(args.ground_truth, args.db, args.tolerance)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(result))
        writer.writeheader()
        writer.writerow(result)
    delay = result["mean_detection_delay_s"]
    delay_text = f"{delay:.2f}s" if delay is not None else "n/a"
    print(
        f"TP={result['tp']} FP={result['fp']} FN={result['fn']} | "
        f"Precision={result['precision']:.3f} Recall={result['recall']:.3f} | "
        f"Mean delay={delay_text}"
    )
    print(f"Wrote evaluation results to {output}")


if __name__ == "__main__":
    main()
