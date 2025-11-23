import sqlite3

class SQLiteTool:
    def __init__(self, db_path):
        """
        Initialize the SQLiteTool with path to DB
        """
        self.db_path = db_path

    def execute(self, sql):
        """
        Execute a SQL query.
        Returns a dict:
        {
            "success": True/False,
            "columns": [],
            "rows": [],
            "error": None or error message
        }
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute(sql)
            # Fetch columns
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            # Fetch rows
            rows = cursor.fetchall()
            conn.commit()
            conn.close()
            return {"success": True, "columns": columns, "rows": rows, "error": None}
        except Exception as e:
            return {"success": False, "columns": [], "rows": [], "error": str(e)}

    def get_schema(self, table_name):
        """
        Get column names for a table
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute(f"PRAGMA table_info({table_name});")
            columns = [row[1] for row in cursor.fetchall()]  # second column is column name
            conn.close()
            return {"success": True, "columns": columns, "error": None}
        except Exception as e:
            return {"success": False, "columns": [], "error": str(e)}

if __name__ == "__main__":
    db_tool = SQLiteTool("data/northwind.sqlite")

    # Test query
    res = db_tool.execute("SELECT * FROM products LIMIT 5;")
    if res["success"]:
        print(res["columns"])
        for row in res["rows"]:
            print(row)
    else:
        print("Error:", res["error"])

    # Test schema
    schema = db_tool.get_schema("products")
    print("Products columns:", schema["columns"])
