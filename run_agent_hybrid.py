#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path
from agent.rag.retrieval import RAGRetriever
from agent.graph_hybrid import build_hybrid_graph

def extract_tables_from_sql(sql: str):
    """Extract table names used in SQL for citations."""
    tables = set()
    for table in ["Orders", "Order Details", "Products", "Customers", "Categories"]:
        pattern = re.compile(r'\b' + re.escape(table) + r'\b', flags=re.IGNORECASE)
        if pattern.search(sql):
            tables.add(table)
    return sorted(list(tables))


def main(batch_path: str, out_path: str, db_path: str = "data/northwind.sqlite"):
    batch_path = Path(batch_path)
    out_path = Path(out_path)
    if not batch_path.exists():
        raise FileNotFoundError(f"Batch file not found: {batch_path}")

    # Initialize retriever and graph nodes
    retriever = RAGRetriever(docs_path=Path("docs"))
    nodes = build_hybrid_graph(retriever, db_path=db_path, optimized_nl2sql=None)

    router = nodes["router"]
    retriever_node = nodes["retriever"]
    planner = nodes["planner"]
    nl2sql = nodes["nl2sql"]
    executor = nodes["executor"]
    synth = nodes["synthesizer"]
    repair = nodes["repair"]
    checkpointer = nodes["checkpointer"]

    outputs = []

    # Process each question in the batch
    with batch_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            qid = item.get("id") or item.get("question")[:20]
            question = item["question"]
            format_hint = item.get("format_hint")

            # --------------------------
            # Determine route: sql | rag | hybrid
            # --------------------------
            route = router.run(question)

            # --------------------------
            # Retrieve doc chunks
            # --------------------------
            doc_chunks = retriever_node.run(question, top_k=4)

            # --------------------------
            # Planner constraints
            # --------------------------
            constraints = planner.run(question, doc_chunks)

            # --------------------------
            # Generate SQL and execute (with repair)
            # --------------------------
            executed_sql = ""
            sql_result = {"success": False, "columns": [], "rows": [], "tables": []}
            used_tables = []

            if route in ("sql", "hybrid"):
                generated_sql = nl2sql.run(question, constraints)
                executed_sql = generated_sql or ""
                used_tables = extract_tables_from_sql(executed_sql)

                # Repair + synth in one call
                synth_out = repair.run(
                    sql_query=executed_sql,
                    executor_node=executor,
                    synth_node=synth,
                    question=question,
                    doc_chunks=doc_chunks,
                    constraints=constraints,
                    route=route,
                    format_hint=format_hint,
                    max_retries=2
                )

                # Ensure DB tables appear in citations
                for t in used_tables:
                    if t not in synth_out["citations"]:
                        synth_out["citations"].append(t)

            else:  # route == rag
                # Direct RAG synthesis without SQL
                synth_out = synth.run(
                    question=question,
                    sql_result=sql_result,
                    doc_chunks=doc_chunks,
                    constraints=constraints,
                    route=route,
                    format_hint=format_hint
                )

            # --------------------------
            # Build output record
            # --------------------------
            out_record = {
                "id": qid,
                "final_answer": synth_out["final_answer"],
                "sql": executed_sql,
                "confidence": float(synth_out.get("confidence", 0.0)),
                "explanation": (sql_result.get("error") or "")[:200] if not sql_result.get("success") else "Executed successfully.",
                "citations": synth_out["citations"]
            }
            outputs.append(out_record)

            # --------------------------
            # Checkpoint / Trace
            # --------------------------
            checkpointer.run({
                "id": qid,
                "route": route,
                "sql": executed_sql,
                "success": sql_result.get("success")
            })

    # --------------------------
    # Save outputs
    # --------------------------
    with out_path.open("w", encoding="utf-8") as fw:
        for obj in outputs:
            fw.write(json.dumps(obj) + "\n")

    print(f"Wrote {len(outputs)} outputs to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True, help="Input JSONL of questions")
    parser.add_argument("--out", required=True, help="Output JSONL file")
    parser.add_argument("--db", default="data/northwind.sqlite", help="Path to sqlite db")
    args = parser.parse_args()
    main(args.batch, args.out, db_path=args.db)
