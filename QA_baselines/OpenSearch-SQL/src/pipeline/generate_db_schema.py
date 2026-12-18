import json
import os
from typing import Any, Dict
from pathlib import Path
from pipeline.utils import node_decorator
from pipeline.pipeline_manager import PipelineManager
from runner.database_manager import DatabaseManager
from llm.model import model_chose
from llm.db_conclusion import db_agent_duckdb


@node_decorator(check_schema_status=False)
def generate_db_schema(task: Any, execution_history: Dict[str, Any]) -> Dict[str, Any]:
    """
    Builds the database schema text (tables, columns, column descriptions,
    example values, foreign keys) from the DuckDB database and asks the LLM for a
    short database / table description. The result is cached in
    <db_root_path>/db_schema.json, so it is generated only once per database.

    Config keys (pipeline_setup["generate_db_schema"]):
        engine:               LLM used for the database description
        column_descriptions:  JSON file {table: {column: description}}
    """
    config, node_name = PipelineManager().get_model_para()
    paths = DatabaseManager()

    chat_model = model_chose(node_name, config["engine"])
    ext_file = Path(paths.db_root_path) / "db_schema.json"

    # 读取已有数据 (cache)
    if os.path.exists(ext_file):
        with open(ext_file, 'r') as f:
            data = json.load(f)
    else:
        data = {}

    db = task.db_id
    existing_entry = data.get(db)

    if existing_entry:
        all_info, db_col = existing_entry
    else:
        DB_info_agent = db_agent_duckdb(chat_model)
        all_info, db_col = DB_info_agent.get_allinfo(
            paths.db_path, db, config.get("column_descriptions"))
        data[db] = [all_info, db_col]
        with open(ext_file, 'w') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

    response = {
        "db_list": all_info,
        "db_col_dic": db_col
    }
    return response
