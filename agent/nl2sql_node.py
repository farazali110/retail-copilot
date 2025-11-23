# agent/nl2sql_node.py
from typing import Dict, Any
from agent.dspy_signatures import NL2SQLSignature
from pathlib import Path
import pickle
import traceback

class NL2SQLNode:
    """
    Node to generate SQL queries from natural language questions.
    Tries to load a DSPy-trained artifact (agent/optimized_nl2sql.pkl).
    Falls back to pattern-based NL2SQLSignature.generate() if artifact missing or broken.
    """

    def __init__(self, model_path: str = "agent/optimized_nl2sql.pkl"):
        self.model_path = Path(model_path)
        self.signature = NL2SQLSignature()
        self.artifact = None
        self.tele = None
        if self.model_path.exists():
            try:
                with open(self.model_path, "rb") as f:
                    data = pickle.load(f)
                # Two supported artifact shapes:
                #  - {"type":"dspy_bootstrap", "tele": <teleprompter object>, ...}
                #  - {"type":"fewshot_examples", "examples": [...] }  (fallback saved by trainer)
                if isinstance(data, dict):
                    if data.get("type") == "dspy_bootstrap" and "tele" in data:
                        self.tele = data["tele"]
                        self.artifact = data
                        print(f"[NL2SQLNode] Loaded DSPy teleprompter from {self.model_path}")
                    elif data.get("type") == "fewshot_examples":
                        # store examples for a very small internal prompt
                        self.artifact = data
                        print(f"[NL2SQLNode] Loaded few-shot examples fallback from {self.model_path}")
                    else:
                        # unknown dict shape - store raw
                        self.artifact = data
                        print(f"[NL2SQLNode] Loaded artifact from {self.model_path} (unknown format)")
                else:
                    self.artifact = data
                    print(f"[NL2SQLNode] Loaded artifact from {self.model_path}")
            except Exception as e:
                print(f"[NL2SQLNode] Failed to load artifact {self.model_path}: {e}")
                traceback.print_exc()
                print("[NL2SQLNode] Falling back to rule-based generator.")
                self.artifact = None
        else:
            print(f"[NL2SQLNode] No optimized artifact found at {self.model_path}. Using fallback generator.")

    def run(self, question: str, constraints: Dict[str, Any] = None) -> str:
        constraints = constraints or {}
        # 1) If teleprompter present, try it
        if self.tele is not None:
            try:
                # tele.generate API may vary; try common shapes
                if hasattr(self.tele, "generate"):
                    sql = self.tele.generate(question=question, constraints=constraints)
                elif hasattr(self.tele, "run"):
                    sql = self.tele.run(question=question, constraints=constraints)
                else:
                    raise RuntimeError("tele artifact has no generate/run method")
                if sql and isinstance(sql, str) and "select" in sql.lower():
                    return sql
            except Exception as e:
                print(f"[NL2SQLNode] tele.generate failed: {e}")
                traceback.print_exc()
                # fallthrough to other fallbacks

        # 2) If artifact is few-shot examples, craft a simple prompt (very small)
        if isinstance(self.artifact, dict) and self.artifact.get("type") == "fewshot_examples":
            examples = self.artifact.get("examples", [])[:8]
            # Basic heuristic: if question contains some keywords, try match to nearest example
            qlow = question.lower()
            for ex in examples:
                if all(tok in qlow for tok in ex["question"].lower().split()[:3]):
                    return ex["sql"]
            # otherwise return first example's SQL as last resort
            if examples:
                return examples[0]["sql"]

        # 3) Fallback: use rule/pattern-based NL2SQLSignature
        try:
            return self.signature.generate(question, constraints)
        except Exception as e:
            print(f"[NL2SQLNode] Signature generator failed: {e}")
            return "SELECT 1;"
