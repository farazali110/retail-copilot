
# -------------------------------
# Hybrid Synthesizer Helper
# -------------------------------
class HybridSynthesizer:
    def run(self, question, sql_result, doc_chunks, constraints, format_hint=None):
        answer = None

        # 1) Use SQL if executed successfully and rows exist
        if sql_result.get("success") and sql_result.get("rows"):
            rows = sql_result["rows"]
            columns = sql_result["columns"]

            if len(columns) == 1:
                answer = rows[0][0]
            elif len(columns) > 1:
                answer = [dict(zip(columns, r)) for r in rows]
        else:
            answer = self._fallback_rag_answer(question, doc_chunks)

        # 2) Enforce format_hint
        answer = self._enforce_format_hint(answer, format_hint)

        # 3) Build citations
        citations = []
        for c in doc_chunks:
            citations.append(f"{c['source']}::chunk{c['chunk_id']}")

        # 4) Confidence heuristic
        confidence = 0.75 if sql_result.get("success") else 0.5

        return {
            "final_answer": answer,
            "citations": citations,
            "confidence": confidence,
        }

    # --------------------------
    # HELPERS
    # --------------------------
    def _fallback_rag_answer(self, question, doc_chunks):
        if not doc_chunks:
            return None
        return doc_chunks[0]["content"]

    def _enforce_format_hint(self, answer, hint):
        if not hint:
            return answer

        # INT
        if hint == "int":
            try:
                return int(float(answer))
            except:
                return 0

        # FLOAT
        if hint == "float":
            try:
                return round(float(answer), 2)
            except:
                return 0.0

        # OBJECT: {key:type,key2:type2}
        if hint.startswith("{") and hint.endswith("}"):
            if not isinstance(answer, dict):
                return {}
            return {k: round(float(v), 2) if isinstance(v, (float, int)) else v for k, v in answer.items()}

        # LIST OF OBJECTS
        if hint.startswith("list"):
            if not isinstance(answer, list):
                return []
            fixed = []
            for row in answer:
                if isinstance(row, dict):
                    fixed.append({k: round(float(v), 2) if isinstance(v, (float, int)) else v for k, v in row.items()})
            return fixed

        return answer
