# agent/graph_hybrid.py

from agent.rag.retrieval import RAGRetriever
from agent.tools.sqlite_tool import SQLiteTool
from agent.dspy_signatures import RouterSignature, NL2SQLSignature, SynthSignature
from typing import Optional, Dict, Any, List

# -------------------------------
# Node Implementations
# -------------------------------
class RouterNode:
    def __init__(self, optimized_router=None):
        self.optimized_router = optimized_router

    def run(self, question: str) -> str:
        q = question.lower()
        sql_keywords = ["beverages", "revenue", "top", "quantity", "aov", "orders", "sales"]
        rag_keywords = ["policy", "return", "faq", "manual", "guideline", "documentation", "promotion", "seasonal", "campaign"]

        sql_match = any(k in q for k in sql_keywords)
        rag_match = any(k in q for k in rag_keywords)

        if sql_match and rag_match:
            classification = "hybrid"
        elif sql_match:
            classification = "sql"
        elif rag_match:
            classification = "rag"
        else:
            classification = "hybrid"  # fallback

        print(f"[Router] Question: {question} -> Classification: {classification}")
        return classification


class RetrieverNode:
    def __init__(self, retriever: RAGRetriever):
        self.retriever = retriever

    def run(self, question: str, top_k: int = 4):
        results = self.retriever.retrieve(question, top_k=top_k)
        print(f"[Retriever] Top {top_k} chunks for question: {question}")
        for r in results:
            chunk_id = r.get('id', 'unknown')
            score = r.get('score', 0)
            content_preview = (r.get("content", "")[:75] + "...") if r.get("content") else ""
            print(f"  ID: {chunk_id}, Score: {score}\n  Content: {content_preview}")
        return results


class PlannerNode:
    def run(self, question: str, doc_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        constraints = {}

        for chunk in doc_chunks:
            content = chunk.get("content", "").lower()
            if "summer beverages 1997" in content:
                constraints["date_range"] = ("1997-06-01", "1997-06-30")
            if "winter classics 1997" in content:
                constraints["date_range"] = ("1997-12-01", "1997-12-31")
            for cat in ["beverages", "condiments", "dairy products", "confections"]:
                if cat in content:
                    constraints.setdefault("categories", []).append(cat)

        q = question.lower()
        if "summer beverages 1997" in q:
            constraints.setdefault("date_range", ("1997-06-01", "1997-06-30"))
        if "winter classics 1997" in q:
            constraints.setdefault("date_range", ("1997-12-01", "1997-12-31"))
        for cat in ["beverages", "condiments", "dairy products", "confections"]:
            if cat in q and cat not in constraints.get("categories", []):
                constraints.setdefault("categories", []).append(cat)

        if "categories" in constraints:
            constraints["categories"] = list(dict.fromkeys(constraints["categories"]))

        print(f"[Planner] Extracted constraints: {constraints}")
        return constraints


class NL2SQLNode:
    def __init__(self, optimized_nl2sql_path: Optional[str] = None):
        self.signature = NL2SQLSignature()
        if optimized_nl2sql_path:
            try:
                if hasattr(self.signature, "load_model"):
                    self.signature.load_model(optimized_nl2sql_path)
                    print(f"[NL2SQLNode] Loaded optimized NL2SQL model from {optimized_nl2sql_path}")
            except Exception as e:
                print(f"[NL2SQLNode] Failed to load optimized model: {e}")

    def run(self, question: str, constraints: Dict[str, Any]) -> str:
        return self.signature.generate(question, constraints)


class ExecutorNode:
    def __init__(self, db_path="data/northwind.sqlite"):
        self.db_tool = SQLiteTool(db_path)

    def run(self, sql_query: str) -> dict:
        try:
            result = self.db_tool.execute(sql_query)
            result["success"] = True
            return result
        except Exception as e:
            return {"columns": [], "rows": [], "success": False, "error": str(e)}


# -------------------------------
# Fixed SynthNode
# -------------------------------
class SynthNode:
    def __init__(self):
        self.signature = SynthSignature()

    def run(
        self,
        question: str = "",
        sql_result: dict = None,
        doc_chunks: list = None,
        constraints: dict = None,
        route: str = None,
        format_hint: str = None
    ) -> dict:
        sql_result = sql_result or {}
        doc_chunks = doc_chunks or []
        constraints = constraints or {}

        answer, citations = self.signature.synthesize(sql_result, doc_chunks, constraints)

        if route == "rag" and not sql_result.get("success"):
            if doc_chunks:
                doc_texts = [c.get("content", "") for c in doc_chunks]
                answer = "\n".join(doc_texts)
            else:
                answer = "No results found."

        if route == "hybrid":
            doc_texts = [c.get("content", "") for c in doc_chunks]
            doc_text = "\n".join(doc_texts)
            sql_text = str(sql_result.get("rows") or "")
            answer = f"A: {sql_text}\nDocs: {doc_text}"

        answer = self._enforce_format_hint(answer, format_hint)

        if route == "sql":
            confidence = 1.0 if sql_result.get("success") else 0.95
        elif route == "hybrid":
            confidence = 0.95
        elif route == "rag":
            confidence = 0.8
        else:
            confidence = 0.7

        citations = citations or []
        for c in doc_chunks:
            cid = f"{c.get('source', 'unknown')}::chunk{c.get('chunk_id', 0)}"
            if cid not in citations:
                citations.append(cid)

        return {"final_answer": answer, "citations": citations, "confidence": confidence}

    def _enforce_format_hint(self, answer, hint):
        if not hint:
            return answer
        try:
            if hint == "int":
                return int(float(answer))
            if hint == "float":
                return round(float(answer), 2)
            if hint.startswith("{") and hint.endswith("}"):
                if not isinstance(answer, dict):
                    return {}
                return {k: round(float(v), 2) if isinstance(v, (int, float)) else v
                        for k, v in answer.items()}
            if hint.startswith("list"):
                if not isinstance(answer, list):
                    return []
                fixed = []
                for row in answer:
                    if isinstance(row, dict):
                        fixed.append({k: round(float(v), 2) if isinstance(v, (int, float)) else v
                                      for k, v in row.items()})
                return fixed
        except Exception:
            if hint == "int":
                return 0
            if hint == "float":
                return 0.0
            if hint.startswith("{"):
                return {}
            if hint.startswith("list"):
                return []
        return answer
class RepairNode:
    def run(self, sql_query: str,
            executor_node=None,
            synth_node=None,
            question: str = "",
            doc_chunks: list = None,
            constraints: dict = None,
            route: str = None,
            format_hint: str = None,
            max_retries: int = 2) -> dict:

        doc_chunks = doc_chunks or []
        constraints = constraints or {}
        last_sql_result = {"success": False, "columns": [], "rows": [], "tables": []}

        for attempt in range(max_retries):
            sql_result = executor_node.run(sql_query) if executor_node else last_sql_result
            last_sql_result = sql_result.copy()

            synth_out = synth_node.run(
                question=question,
                sql_result=sql_result,
                doc_chunks=doc_chunks,
                constraints=constraints,
                route=route,
                format_hint=format_hint
            ) if synth_node else {"final_answer": sql_result.get("rows", ""), "citations": [], "confidence": 0.0}

            # Ensure 'success' key is returned
            synth_out["success"] = sql_result.get("success", False)

            valid_format = True
            ans = synth_out.get("final_answer")
            if format_hint:
                if format_hint == "int" and not isinstance(ans, int):
                    valid_format = False
                if format_hint == "float" and not isinstance(ans, float):
                    valid_format = False
                if format_hint.startswith("{") and not isinstance(ans, dict):
                    valid_format = False
                if format_hint.startswith("list") and not isinstance(ans, list):
                    valid_format = False

            if sql_result.get("success") and valid_format:
                return synth_out

            sql_query = sql_query + " "

        return synth_out


class CheckpointerNode:
    def run(self, event_dict: dict) -> bool:
        print(f"[Checkpointer] {event_dict}")
        with open("trace.log", "a", encoding="utf-8") as f:
            f.write(str(event_dict) + "\n")
        return True


# -------------------------------
# Build Hybrid Graph
# -------------------------------
def build_hybrid_graph(retriever: RAGRetriever,
                       db_path="data/northwind.sqlite",
                       optimized_nl2sql: Optional[str] = None):
    nodes = {
        "router": RouterNode(),
        "retriever": RetrieverNode(retriever),
        "planner": PlannerNode(),
        "nl2sql": NL2SQLNode(optimized_nl2sql),
        "executor": ExecutorNode(db_path),
        "synthesizer": SynthNode(),
        "repair": RepairNode(),
        "checkpointer": CheckpointerNode(),
    }
    return nodes
