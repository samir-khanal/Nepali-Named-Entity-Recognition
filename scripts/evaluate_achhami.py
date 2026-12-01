#!/usr/bin/env python3
"""Evaluates trained models on the Achhami dialect."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ["WANDB_DISABLED"] = "true"
os.environ["WANDB_MODE"] = "disabled"

sys.path.append(str(Path(__file__).parent.parent))
from src.baseline_trainer import NERTrainer
from src.dialect_converter import (
    backup_standard_test,
    convert_achhami_to_conll,
    restore_standard_test,
)

MODEL_NAMES = {
    "xlm-roberta": "xlm-roberta-base",
    "mbert": "bert-base-multilingual-cased",
    "distilbert": "distilbert-base-multilingual-cased",
}

def evaluate_one(model_key: str, data_dir: Path, seed: int) -> dict:
    model_dir = Path("models/baseline") / model_key
    if not (model_dir / "final_model").exists():
        print(f"  Skipping {model_key}: no final_model at {model_dir}")
        return None
    trainer = NERTrainer(
        model_name=MODEL_NAMES[model_key], data_dir=data_dir,
        output_dir=model_dir, batch_size=64, seed=seed,
    )
    trainer.load_data()
    if trainer.test_dataset is None:
        return None
    return trainer.evaluate()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="xlm-roberta", choices=list(MODEL_NAMES.keys()) + ["all"])
    parser.add_argument("--csv", default="data/raw/dialect_dataset.csv")
    parser.add_argument("--data_dir", default="data/raw")
    parser.add_argument("--output", default="results/achhami")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    test_path = data_dir / "EverestNER-test-bio.txt"
    csv_path = Path(args.csv)
    out_dir = Path(args.output)

    backup = backup_standard_test(test_path)
    print(f"Backed up Standard Nepali test file -> {backup.name}")

    n_sent, n_ent, n_matched = convert_achhami_to_conll(csv_path, test_path)
    print(f"Converted {n_sent} sentences, {n_ent} entities, matched {n_matched}")

    all_results = {}
    try:
        models = list(MODEL_NAMES.keys()) if args.model == "all" else [args.model]
        for key in models:
            print(f"\nEvaluating {key} ...")
            res = evaluate_one(key, data_dir, args.seed)
            if res:
                all_results[key] = res
                print(f"  F1: {res['f1']*100:.2f}%")
    finally:
        restore_standard_test(test_path)
        print(f"\nRestored Standard Nepali test file")

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"achhami_{args.model}_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

if __name__ == "__main__":
    main()