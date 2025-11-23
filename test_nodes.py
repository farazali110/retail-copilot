import unittest
from agent.graph_hybrid import RouterNode, RetrieverNode, PlannerNode, NL2SQLNode, SynthNode, ExecutorNode, RepairNode

class TestHybridAgent(unittest.TestCase):

    def test_router_node(self):
        router = RouterNode()
        self.assertEqual(router.run("Revenue for beverages"), "sql")
        self.assertEqual(router.run("Return policy"), "rag")
        self.assertEqual(router.run("Revenue and policy"), "hybrid")

    def test_planner_node(self):
        planner = PlannerNode()
        constraints = planner.run("summer beverages 1997", [])
        self.assertIn("date_range", constraints)

    def test_nl2sql_node(self):
        nl2sql = NL2SQLNode()
        sql = nl2sql.run("Revenue for beverages", {})
        self.assertIn("SELECT", sql.upper())

    def test_executor_node(self):
        executor = ExecutorNode(db_path="data/northwind.sqlite")
        result = executor.run("SELECT 1;")
        self.assertTrue(result["success"])

    def test_repair_node(self):
        executor = ExecutorNode(db_path="data/northwind.sqlite")
        repair = RepairNode()
        result = repair.run("SELECT 1;", executor)
        self.assertTrue(result["success"])

    def test_synth_node_sql(self):
        synth = SynthNode()
        sql_result = {"success": True, "columns": ["A"], "rows": [(123,)], "tables": ["Orders"]}
        out = synth.run("Test question", sql_result, [], {}, route="sql")
        self.assertEqual(out["confidence"], 1.0)
        self.assertIn("123", out["final_answer"])

    def test_synth_node_rag(self):
        synth = SynthNode()
        doc_chunks = [{"id": "doc1", "content": "This is a test doc"}]
        out = synth.run("Test question", {}, doc_chunks, {}, route="rag")
        self.assertEqual(out["confidence"], 0.8)
        self.assertIn("This is a test doc", out["final_answer"])

    def test_synth_node_hybrid(self):
        synth = SynthNode()
        sql_result = {"success": True, "columns": ["A"], "rows": [(123,)], "tables": ["Orders"]}
        doc_chunks = [{"id": "doc1", "content": "Doc content"}]
        out = synth.run("Test question", sql_result, doc_chunks, {}, route="hybrid")
        self.assertEqual(out["confidence"], 0.95)
        self.assertIn("123", out["final_answer"])
        self.assertIn("Doc content", out["final_answer"])

if __name__ == "__main__":
    unittest.main()
