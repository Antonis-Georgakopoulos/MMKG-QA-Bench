"""Download the images of a graph from the URLs in its manifest.tsv.

Run it on a graph folder that holds a manifest.tsv:
  FB15K-237/manifest.tsv  (freebase_id, file, source_url)
  DB15K/manifest.tsv      (dbimg_id, dbpedia_uri, freebase_id, file, source_url)

Images are saved to <graph>/images/<image id>/<name>.jpg, e.g.
  FB15K-237/images/FBIMG00001/google_4.jpg
  DB15K/images/DBIMG00003/google_1.jpg
which is the layout the <graph>_ImageIndex.txt files refer to. In the FB15K-237 manifest
the file column names folders by Freebase id (m.010016/google_3.jpg); the folder is mapped
to its FBIMG id with FB15K-237/FB15K_ImageIndex.txt. The image file name is kept as is.

Each image is converted to an RGB JPEG, resized to fit 500x500 and saved at quality 90.
Old links may be dead or now serve a different picture, so some images will be missing
or differ from the ones used in the paper.

A log with one row per manifest entry (file, status ok / skipped / http_<code> / error,
detail, url) is written to <graph>/download_log.tsv. Re-running skips files that exist.

usage: python3 download_images.py GRAPH_DIR [--out DIR] [--workers 64] [--limit N]
  e.g. python3 download_images.py FB15K-237
       python3 download_images.py DB15K
"""
import argparse, csv, io, os, re, sys, threading, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

warnings.filterwarnings("ignore")
import requests
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = 200_000_000

p = argparse.ArgumentParser()
p.add_argument("graph_dir", help="graph folder holding manifest.tsv, e.g. FB15K-237 or DB15K")
p.add_argument("--out", help="images folder (default: <graph_dir>/images)")
p.add_argument("--workers", type=int, default=64)
p.add_argument("--timeout", type=float, default=10)
p.add_argument("--limit", type=int, default=0, help="only the first N rows (for testing)")
args = p.parse_args()

manifest = os.path.join(args.graph_dir, "manifest.tsv")
out_dir = args.out or os.path.join(args.graph_dir, "images")
log_path = os.path.join(args.graph_dir, "download_log.tsv")

with open(manifest, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f, delimiter="\t")
    columns = reader.fieldnames
    manifest_rows = list(reader)

if "dbimg_id" in columns:  # DB15K: file is already <DBIMG id>/<name>
    def target(row):
        return row["file"]
elif "freebase_id" in columns:  # FB15K-237: file is m.<id>/<name>, folder becomes FBIMG id
    index_path = os.path.join(args.graph_dir, "FB15K_ImageIndex.txt")
    with open(index_path, encoding="utf-8") as f:
        fbimg = dict(line.rstrip("\n").split("\t") for line in f if line.strip())

    def target(row):
        folder = fbimg.get(row["freebase_id"])
        if folder is None:
            return None
        return f"{folder}/{row['file'].split('/', 1)[1]}"
else:
    sys.exit(f"unknown manifest columns: {columns}")

rows, unmapped = [], []
for row in manifest_rows:
    file = target(row)
    if file is None:
        unmapped.append((row["file"], "error", "freebase id not in image index", row["source_url"]))
    else:
        rows.append((file, row["source_url"]))
if args.limit:
    rows = rows[: args.limit]

ESC = re.compile(r"\\u([0-9a-fA-F]{4})")
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; research-image-fetcher/1.0)"}
local = threading.local()


def session():
    if not hasattr(local, "s"):
        local.s = requests.Session()
        local.s.headers.update(HEADERS)
    return local.s


def fetch(file, url):
    dest = os.path.join(out_dir, file)
    if os.path.exists(dest):
        return file, "skipped", "already downloaded", url
    real_url = ESC.sub(lambda m: chr(int(m[1], 16)), url)
    try:
        r = session().get(real_url, timeout=args.timeout, stream=True)
        if r.status_code != 200:
            return file, f"http_{r.status_code}", "", url
        data = r.raw.read(20_000_000, decode_content=True)
        im = Image.open(io.BytesIO(data))
        im.thumbnail((500, 500))
        im = im.convert("RGB")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        im.save(dest, "JPEG", quality=90)
        return file, "ok", f"{im.size[0]}x{im.size[1]}", url
    except Exception as e:
        return file, "error", type(e).__name__, url


os.makedirs(out_dir, exist_ok=True)
results, done = list(unmapped), 0
with ThreadPoolExecutor(args.workers) as ex:
    for fut in as_completed([ex.submit(fetch, f, u) for f, u in rows]):
        results.append(fut.result())
        done += 1
        if done % 500 == 0 or done == len(rows):
            ok = sum(r[1] in ("ok", "skipped") for r in results)
            print(f"{done}/{len(rows)} processed, {ok} available", flush=True)

results.sort()
with open(log_path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, delimiter="\t", lineterminator="\n")
    w.writerow(["file", "status", "detail", "source_url"])
    w.writerows(results)

counts = {}
for r in results:
    counts[r[1]] = counts.get(r[1], 0) + 1
print(f"rows: {len(results)} -> {out_dir} (log: {log_path})")
for k in sorted(counts, key=lambda k: -counts[k]):
    print(f"  {k}: {counts[k]}")
