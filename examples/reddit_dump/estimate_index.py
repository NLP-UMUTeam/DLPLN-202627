import json
import sqlite3
import time
import zstandard as zstd

from pathlib import Path

SOURCE = Path("data/RC_2025.zst")
DB = Path("comments_sample.sqlite3")
LIMIT = 200_000

if DB.exists():
    DB.unlink()

con = sqlite3.connect(DB)

con.execute("""
    CREATE TABLE comments (
        id TEXT PRIMARY KEY,
        link_id TEXT NOT NULL,
        body TEXT,
        score INTEGER,
        created_utc INTEGER
    )
""")

inicio = time.perf_counter()
batch = []
count = 0

with open(SOURCE, "rb") as f:
    reader = zstd.ZstdDecompressor().stream_reader(f)

    import io

    with io.TextIOWrapper(reader, encoding="utf-8") as stream:
        for line in stream:
            obj = json.loads(line)

            batch.append((
                obj.get("id"),
                obj.get("link_id"),
                obj.get("body"),
                obj.get("score"),
                int(obj.get("created_utc") or 0)
            ))

            if len(batch) >= 5000:
                con.executemany(
                    "INSERT INTO comments VALUES (?, ?, ?, ?, ?)",
                    batch
                )
                batch.clear()

            count += 1

            if count >= LIMIT:
                break

if batch:
    con.executemany(
        "INSERT INTO comments VALUES (?, ?, ?, ?, ?)",
        batch
    )

con.commit()

# Medimos la tabla antes de crear el índice secundario
size_before = con.execute(
    "PRAGMA page_count"
).fetchone()[0] * con.execute(
    "PRAGMA page_size"
).fetchone()[0]

print("Creando índice por link_id...")

con.execute("""
    CREATE INDEX idx_comments_link_id
    ON comments(link_id)
""")
con.commit()

size_after = con.execute(
    "PRAGMA page_count"
).fetchone()[0] * con.execute(
    "PRAGMA page_size"
).fetchone()[0]
 
con.close()

print(f"\nComentarios: {count:,}")
print(f"Tamaño tabla + clave primaria: {size_before / 1024**2:.2f} MB")
print(f"Tamaño total con índice: {size_after / 1024**2:.2f} MB")
print(f"Coste adicional del índice: {(size_after-size_before) / 1024**2:.2f} MB")
print(f"Bytes por comentario: {size_after / count:.1f}")
print(f"Tiempo total: {time.perf_counter()-inicio:.1f} segundos")