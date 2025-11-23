# Retail Analytics Copilot (DSPy + LangGraph)

## Project Description

This project implements a **local AI agent** that answers retail analytics questions using:

* **RAG (Retrieval-Augmented Generation)** over local documents (`docs/`)
* **SQL queries** on a local SQLite database (`Northwind`)
* **Hybrid reasoning** using a **stateful LangGraph pipeline** with ≥6 nodes

The agent produces **typed, auditable answers** with citations to both database tables and document chunks. It is optimized using **DSPy** for **NL→SQL query generation** and can repair SQL queries or outputs up to 2 times.

**Goal:** Build a fully local, deterministic Retail Analytics Copilot that responds to structured questions about products, sales, and policies using Northwind data.

---

## Installation

1. Clone the repository:

```bash
git clone <your-github-repo-url>
cd Retailcopilot
```

2. Create and activate a Python virtual environment:

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

---

## CLI Usage

Run the agent on the provided evaluation questions:

```bash
python run_agent_hybrid.py --batch sample_questions_hybrid_eval.jsonl --out outputs_hybrid.jsonl
```

* `--batch` : JSONL file containing questions
* `--out` : JSONL file to write outputs
* Each output follows the **format_hint** and includes `final_answer`, `sql` (if executed), `confidence`, `explanation`, and `citations`.

---

## Example Output

```json
{
  "id": "hybrid_revenue_beverages_summer_1997",
  "final_answer": 12345.67,
  "sql": "SELECT SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) ...",
  "confidence": 0.95,
  "explanation": "Revenue calculated from Order Details and Products tables during Summer Beverages 1997.",
  "citations": ["Orders", "Order Details", "Products", "marketing_calendar::chunk1"]
}
```

---

## DSPy Optimization

* **Module optimized:** NL→SQL node
* **Approach:** Fine-tuned DSPy model on handcrafted SQL examples for better valid-SQL generation
* **Impact:** Improved **SQL success rate** and adherence to `format_hint` (before → after metric shown in code/trace)

---

## Assumptions

* If `CostOfGoods` is not present in the database, assume:

```text
CostOfGoods ≈ 70% of UnitPrice
```

* SQL repair loop limited to **2 iterations** for resilience
* Local models only (Phi-3.5-mini-instruct via Ollama)
