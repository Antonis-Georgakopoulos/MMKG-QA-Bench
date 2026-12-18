"""
Build the two files the pipeline step `column_retrieve_and_other_info` needs,
for a DuckDB database (the repo's own src/database_process/make_emb.py and
data_preprocess.py only handle BIRD's SQLite files):

1. Value embeddings (<db folder>/emb/<db_id>.pkl.gz and <db_id>_value.pkl.gz):
   every distinct text value of the chosen columns, embedded with BGE. The step
   uses them to find stored values close to the words in a question.
   URIs, image paths and ids are skipped: they're not useful to search.

2. Schema in BIRD/Spider format (<db folder>/data_preprocess/tables.json):
   tables, columns, types and foreign keys. The database declares no foreign
   keys, so the known joins are listed in FOREIGN_KEYS below (per dataset).

Usage:
  uv run --no-project -p 3.12 --with-requirements preprocessing/requirements.txt \
      --with sentence-transformers preprocessing/column_retrieval_preprocessing.py --dataset fb15k
"""

import argparse
import gzip
import json
import pickle
from pathlib import Path

import duckdb

import dataset_paths

REPO = Path(__file__).resolve().parent.parent

# Text columns whose values are worth searching, per dataset.
EMBED_COLUMNS = {
    "db15k": [
        "entities.name",
        "relations.name",
        "relations.uri",
        "numerical_triples.attribute",
        "numerical_triples.datatype",
    ],
    "fb15k": [  # entity_names.name is the same as entities.name, so it's not repeated
        "entities.name",
        "relations.name",
        "relations.uri",
        "numerical_triples.attribute",
    ],
}

# (from table.column, to table.column), per dataset
_COMMON_KEYS = [
    ("entity_triples.head", "entities.uri"),
    ("entity_triples.tail", "entities.uri"),
    ("entity_triples.relation", "relations.uri"),
    ("numerical_triples.entity", "entities.uri"),
    ("images.entity", "entities.uri"),
    ("image_index.entity", "entities.uri"),
]
FOREIGN_KEYS = {
    "db15k": _COMMON_KEYS + [("same_as.entity", "entities.uri")],
    "fb15k": _COMMON_KEYS + [("entity_names.entity", "entities.uri")],
}


def build_tables_json(con, db_id, foreign_keys):
    tables = [r[0] for r in con.execute(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema = 'main' ORDER BY table_type, table_name").fetchall()]
    col_orig, col_nat, col_types, index = [[-1, "*"]], [[-1, "*"]], ["text"], {}
    for ti, t in enumerate(tables):
        for c, dt in con.execute(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_name = ? ORDER BY ordinal_position", [t]).fetchall():
            index[f"{t}.{c}"] = len(col_orig)
            col_orig.append([ti, c])
            col_nat.append([ti, c.replace("_", " ")])
            col_types.append("number" if dt in ("BIGINT", "INTEGER", "DOUBLE") else
                             "time" if dt in ("DATE", "TIMESTAMP") else "text")
    return [{
        "db_id": db_id,
        "table_names_original": tables,
        "table_names": [t.replace("_", " ") for t in tables],
        "column_names_original": col_orig,
        "column_names": col_nat,
        "column_types": col_types,
        "primary_keys": [index[k] for k in ("entities.uri", "relations.uri") if k in index],
        "foreign_keys": [[index[a], index[b]] for a, b in foreign_keys],
    }]


def build_embeddings(con, model_name, columns):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    emb, values = {}, {}
    for key in columns:
        t, c = key.split(".")
        vals = [r[0] for r in con.execute(
            f'SELECT DISTINCT "{c}" FROM "{t}" WHERE "{c}" IS NOT NULL AND length("{c}") < 100').fetchall()]
        print(f"{key}: {len(vals)} values")
        emb[key] = model.encode(vals, batch_size=128, show_progress_bar=True)
        values[key] = vals
    return emb, values


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    dataset_paths.add_argument(p)
    p.add_argument("--db", help="default: data/duckdb_<dataset>/<dataset>_raw.duckdb")
    p.add_argument("--bert-model", default="BAAI/bge-large-en-v1.5")
    args = p.parse_args()

    db_path = Path(args.db or dataset_paths.paths(args.dataset).db).resolve()
    db_root, db_id = db_path.parent, db_path.stem
    con = duckdb.connect(str(db_path), read_only=True)

    tables_json = db_root / "data_preprocess/tables.json"
    tables_json.parent.mkdir(parents=True, exist_ok=True)
    tables_json.write_text(json.dumps(build_tables_json(con, db_id, FOREIGN_KEYS[args.dataset]), indent=2))
    print(f"Saved {tables_json}")

    emb, values = build_embeddings(con, args.bert_model, EMBED_COLUMNS[args.dataset])
    emb_dir = db_root / "emb"
    emb_dir.mkdir(exist_ok=True)
    for name, obj in ((db_id, emb), (f"{db_id}_value", values)):
        with gzip.open(emb_dir / f"{name}.pkl.gz", "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved embeddings to {emb_dir}")


if __name__ == "__main__":
    main()
