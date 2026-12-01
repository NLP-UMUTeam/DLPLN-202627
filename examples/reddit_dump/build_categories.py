
import csv
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from extract_reddit_dump import read_zst_jsonl, valid_text

RS = Path("data/RS_2025.zst")
INDEX = Path("/data/dlpln/reddit-index/RC_2025_by_thread.idx.tsv")
DB = Path("/data/dlpln/reddit-index/categories_work.sqlite")
OUTPUT = Path("categories.csv")

# Creamos una base de trabajo nueva
if DB.exists():
    DB.unlink()

con = sqlite3.connect(DB)
con.execute("PRAGMA journal_mode=OFF")
con.execute("PRAGMA synchronous=OFF")

con.execute("""
    CREATE TABLE posts (
        id TEXT PRIMARY KEY,
        subreddit TEXT,
        eligible INTEGER
    ) WITHOUT ROWID
""")

stats = defaultdict(lambda: {
    "publicaciones": 0,
    "elegibles": 0,
    "primera_fecha": None,
    "ultima_fecha": None,
})

print("1/3 · Procesando publicaciones RS...", flush=True)

batch = []

for post in read_zst_jsonl(RS):
    name = str(post.get("subreddit", "")).strip()
    if not name:
        continue

    key = name.casefold()
    s = stats[key]
    s["publicaciones"] += 1

    try:
        ncomments = int(post.get("num_comments") or 0)
    except (ValueError, TypeError):
        ncomments = 0

    eligible = (
        bool(post.get("id"))
        and not post.get("over_18")
        and ncomments >= 20
        and (
            valid_text(post.get("title"), 40)
            or valid_text(post.get("selftext"), 40)
        )
    )

    if eligible:
        s["elegibles"] += 1

    try:
        date = datetime.fromtimestamp(
            float(post["created_utc"]),
            tz=timezone.utc
        ).date().isoformat()
        if s["primera_fecha"] is None or date < s["primera_fecha"]:
            s["primera_fecha"] = date
        if s["ultima_fecha"] is None or date > s["ultima_fecha"]:
            s["ultima_fecha"] = date
    except (ValueError, TypeError, OverflowError, OSError, KeyError):
        pass

    if post.get("id"):
        batch.append((str(post["id"]), key, int(eligible)))

    if len(batch) >= 10000:
        con.executemany(
            "INSERT OR REPLACE INTO posts VALUES (?, ?, ?)", batch
        )
        con.commit()
        batch.clear()

if batch:
    con.executemany(
        "INSERT OR REPLACE INTO posts VALUES (?, ?, ?)", batch
    )
    con.commit()

print("2/3 · Cargando índice de comentarios...", flush=True)

con.execute("""
    CREATE TABLE threads (
        id TEXT,
        comment_count INTEGER
    )
""")

batch = []
with INDEX.open("r", encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        link_id = row["link_id"]
        post_id = link_id.removeprefix("t3_")
        batch.append((post_id, int(row["comment_count"])))

        if len(batch) >= 10000:
            con.executemany(
                "INSERT INTO threads VALUES (?, ?)", batch
            )
            con.commit()
            batch.clear()

if batch:
    con.executemany("INSERT INTO threads VALUES (?, ?)", batch)
    con.commit()

print("3/3 · Cruzando publicaciones y comentarios...", flush=True)

results = con.execute("""
    SELECT
        p.subreddit,
        COUNT(*) AS hilos,
        SUM(t.comment_count) AS comentarios,
        SUM(p.eligible) AS hilos_elegibles,
        SUM(CASE WHEN p.eligible = 1
                 THEN t.comment_count ELSE 0 END)
            AS comentarios_elegibles
    FROM threads t
    JOIN posts p ON p.id = t.id
    GROUP BY p.subreddit
""").fetchall()

for name, hilos, comments, eligible, eligible_comments in results:
    s = stats[name]
    s["hilos_con_comentarios"] = hilos
    s["comentarios"] = comments
    s["elegibles_con_comentarios"] = eligible
    s["comentarios_elegibles"] = eligible_comments

columns = [
    "subreddit", "publicaciones", "elegibles",
    "hilos_con_comentarios", "comentarios",
    "elegibles_con_comentarios", "comentarios_elegibles",
    "primera_fecha", "ultima_fecha"
]

with OUTPUT.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()

    for name, s in sorted(
        stats.items(),
        key=lambda item: item[1]["elegibles"],
        reverse=True
    ):
        writer.writerow({
            "subreddit": name,
            "publicaciones": s["publicaciones"],
            "elegibles": s["elegibles"],
            "hilos_con_comentarios": s.get("hilos_con_comentarios", 0),
            "comentarios": s.get("comentarios", 0),
            "elegibles_con_comentarios": s.get(
                "elegibles_con_comentarios", 0
            ),
            "comentarios_elegibles": s.get(
                "comentarios_elegibles", 0
            ),
            "primera_fecha": s["primera_fecha"],
            "ultima_fecha": s["ultima_fecha"]
        })

con.close()

print(f"Terminado: {len(stats)} subreddits")
print(f"Catálogo: {OUTPUT.resolve()}")
print(f"Base temporal: {DB}")


