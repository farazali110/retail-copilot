#!/usr/bin/env python3
# agent/dspy_train_nl2sql.py

import argparse
import json
import random
import sqlite3
import pickle
from typing import List, Dict, Any

TRAIN_DEFAULT = "train_nl2sql.jsonl"
OUT_PATH_DEFAULT = "agent/optimized_nl2sql.pkl"


def load_examples(path: str) -> List[Dict[str, str]]:
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            q = obj.get("question") or obj.get("Question")
            sql = obj.get("sql")
            if q and sql:
                examples.append({"question": q, "sql": sql})
    return examples


def simple_valid_sql_check(sql: str) -> bool:
    return bool(sql) and "select" in sql.lower()


def execute_sql(db_path: str, sql: str):
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchmany(5)
        conn.close()
        return True, rows
    except Exception as e:
        return False, str(e)


def evaluate_model_on_examples(generate_fn, examples: List[Dict[str, Any]], db_path: str):
    total = len(examples)
    if total == 0:
        return 0.0, 0.0
    valid_count = 0
    exec_success = 0
    for ex in examples:
        gen_sql = generate_fn(ex["question"], {})
        if simple_valid_sql_check(gen_sql):
            valid_count += 1
            ok, _ = execute_sql(db_path, gen_sql)
            if ok:
                exec_success += 1
    return valid_count / total, exec_success / total


def main(train_path: str, db_path: str, out_path: str):
    examples = load_examples(train_path)
    if not examples:
        print("No training examples found in", train_path)
        return

    # -------------------
    # Baseline generator
    # -------------------
    try:
        from agent.dspy_signatures import NL2SQLSignature
        baseline = NL2SQLSignature()
        baseline_fn = lambda q, c: baseline.generate(q, c)
    except Exception:
        print("Warning: Could not load NL2SQLSignature. Baseline = SELECT 1;")
        baseline_fn = lambda q, c: "SELECT 1;"

    baseline_valid, baseline_exec = evaluate_model_on_examples(baseline_fn, examples, db_path)
    print(f"[Baseline] valid={baseline_valid:.2f}, exec-success={baseline_exec:.2f}")

    # -------------------
    # Try DSPy
    # -------------------
    try:
        from dspy.teleprompt import BootstrapFewShot
        from agent.dspy_signatures import NL2SQLSignature
        dsp_available = True
    except Exception:
        dsp_available = False

    if not dsp_available:
        print("DSPy not available. Saving fallback artifact...")
        with open(out_path, "wb") as fw:
            pickle.dump({"type": "fewshot_examples", "examples": examples}, fw)
        print(f"Saved fallback artifact to {out_path}")
        return

    print("DSPy found — building BootstrapFewShot teleprompter...")

    random.shuffle(examples)
    n = len(examples)
    split = max(1, int(0.8 * n))
    train_examples = examples[:split]

    # Compile BootstrapFewShot with examples directly
    try:
        tele = BootstrapFewShot(student=NL2SQLSignature(), trainset=train_examples[:20])
    except Exception as e:
        print(f"Failed to initialize BootstrapFewShot: {e}")
        print("Falling back to baseline signature only.")
        tele = None

    def tele_generate_fn(q, constraints):
        if tele is None:
            return baseline_fn(q, constraints)
        try:
            return tele.generate(question=q, constraints=constraints)
        except Exception:
            return baseline_fn(q, constraints)

    # Evaluate
    after_valid, after_exec = evaluate_model_on_examples(tele_generate_fn, examples, db_path)
    print(f"[After training] valid={after_valid:.2f}, exec={after_exec:.2f}")

    # Save artifact
    with open(out_path, "wb") as fw:
        pickle.dump({"type": "dspy_bootstrap", "tele": tele, "train_examples": train_examples}, fw)
    print(f"Saved optimized NL2SQL artifact to {out_path}")

    # Summary
    print("--- Summary ---")
    print(f"Baseline valid-SQL rate: {baseline_valid:.2f}")
    print(f"Optimized valid-SQL rate: {after_valid:.2f}")
    print(f"Baseline exec-success rate: {baseline_exec:.2f}")
    print(f"Optimized exec-success rate: {after_exec:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default=TRAIN_DEFAULT, help="Training JSONL (question+sql)")
    parser.add_argument("--db", default="data/northwind.sqlite", help="Path to sqlite db")
    parser.add_argument("--out", default=OUT_PATH_DEFAULT, help="Where to save optimized artifact")
    args = parser.parse_args()
    main(args.train, args.db, args.out)
