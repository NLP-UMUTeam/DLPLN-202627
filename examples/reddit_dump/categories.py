#!/usr/bin/env python3
"""Genera un catálogo de subreddits a partir de un volcado RS (.zst).

Ejemplo:
    python categories.py --submissions data/RS_2025.zst --output-dir catalog

Solo lee publicaciones (RS). No estima el número de comentarios realmente
recuperables desde RC; 'num_comments' es el contador declarado en Reddit.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import zstandard as zstd
from tqdm import tqdm


def valid_text(value: object, min_length: int) -> bool:
    """Mismos criterios básicos de texto que extract_reddit_dump.py."""
    if not isinstance(value, str):
        return False
    value = value.strip()
    if len(value) < min_length or value.lower() in {"[deleted]", "[removed]"}:
        return False
    return not (value.startswith(("http://", "https://")) and len(value.split()) == 1)


def iter_submissions(path: Path):
    """Lee JSONL comprimido sin cargar el fichero completo en memoria."""
    with path.open("rb") as source:
        with tqdm.wrapattr(
            source, "read", total=path.stat().st_size,
            desc="Analizando RS", unit="B", unit_scale=True, unit_divisor=1024,
        ) as tracked:
            with zstd.ZstdDecompressor().stream_reader(tracked) as reader:
                with io.TextIOWrapper(reader, encoding="utf-8", errors="replace") as lines:
                    for line in lines:
                        if not line.strip():
                            continue
                        try:
                            post = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(post, dict):
                            yield post


def scan_categories(path: Path, min_comments: int, min_length: int):
    """Cuenta publicaciones totales y elegibles para extracción por subreddit."""
    categories = defaultdict(lambda: {
        "subreddit": "", "submissions": 0, "eligible_submissions": 0,
        "first_utc": None, "last_utc": None,
    })
    total = 0
    for post in iter_submissions(path):
        total += 1
        name = post.get("subreddit")
        if not isinstance(name, str) or not name.strip():
            continue
        name = name.strip()
        row = categories[name.casefold()]
        row["subreddit"] = name
        row["submissions"] += 1

        # Rango temporal de todas las publicaciones de la comunidad.
        try:
            timestamp = float(post["created_utc"])
            if timestamp >= 0:
                row["first_utc"] = min(row["first_utc"], timestamp) if row["first_utc"] is not None else timestamp
                row["last_utc"] = max(row["last_utc"], timestamp) if row["last_utc"] is not None else timestamp
        except (KeyError, ValueError, TypeError, OverflowError):
            pass

        # Reproduce la elegibilidad inicial del extractor de publicaciones.
        try:
            comments = int(post.get("num_comments") or 0)
        except (ValueError, TypeError):
            comments = 0
        if (post.get("id") and not post.get("over_18")
                and comments >= min_comments
                and (valid_text(post.get("title"), min_length)
                     or valid_text(post.get("selftext"), min_length))):
            row["eligible_submissions"] += 1

    def iso(value):
        return datetime.fromtimestamp(value, tz=timezone.utc).date().isoformat() if value is not None else ""

    rows = []
    for row in categories.values():
        rows.append({
            "subreddit": row["subreddit"],
            "submissions": row["submissions"],
            "eligible_submissions": row["eligible_submissions"],
            "first_date": iso(row["first_utc"]),
            "last_date": iso(row["last_utc"]),
        })
    rows.sort(key=lambda r: (-r["eligible_submissions"], -r["submissions"], r["subreddit"].casefold()))
    return rows, total


def save_catalog(rows: list[dict], total: int, args):
    """Exporta el catálogo completo y una tabla Markdown para consulta rápida."""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "subreddits.csv"
    json_path = args.output_dir / "subreddits.json"
    md_path = args.output_dir / "subreddits.md"

    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "subreddit", "submissions", "eligible_submissions", "first_date", "last_date"
        ])
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps({
        "source": args.submissions.name,
        "filters": {"min_comments": args.min_comments, "min_post_length": args.min_post_length,
                    "exclude_over_18": True},
        "total_submissions": total,
        "num_subreddits": len(rows),
        "subreddits": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    visible = [r for r in rows if r["eligible_submissions"] >= args.min_eligible][:args.top]
    lines = [
        "# Catálogo de subreddits (volcado RS)", "",
        f"Origen: `{args.submissions.name}`. Publicaciones totales: {total:,}. "
        f"Subreddits encontrados: {len(rows):,}.", "",
        f"Elegible = publicación con ID, texto ≥ {args.min_post_length} caracteres "
        f"(título o cuerpo), al menos {args.min_comments} comentarios declarados "
        "y no marcada como adulta. **No garantiza comentarios válidos en RC.**", "",
        "| Subreddit | Publicaciones | Elegibles | Primera fecha | Última fecha |",
        "|---|---:|---:|---|---|",
    ]
    lines.extend(f"| r/{r['subreddit']} | {r['submissions']:,} | {r['eligible_submissions']:,} | "
                 f"{r['first_date']} | {r['last_date']} |" for r in visible)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Publicaciones analizadas: {total:,}; subreddits: {len(rows):,}")
    print(f"Catálogo completo: {csv_path} y {json_path}")
    print(f"Resumen ({len(visible)} subreddits): {md_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--submissions", type=Path, required=True, help="Ruta al volcado RS_2025.zst")
    parser.add_argument("--output-dir", type=Path, default=Path("catalog"))
    parser.add_argument("--min-comments", type=int, default=20)
    parser.add_argument("--min-post-length", type=int, default=40)
    parser.add_argument("--min-eligible", type=int, default=100, help="Mínimo de elegibles para aparecer en el Markdown")
    parser.add_argument("--top", type=int, default=100, help="Máximo de filas del Markdown (CSV/JSON siempre completos)")
    args = parser.parse_args()
    if not args.submissions.is_file():
        parser.error(f"No existe el archivo: {args.submissions}")
    if min(args.min_comments, args.min_post_length, args.min_eligible, args.top) < 0:
        parser.error("Los límites no pueden ser negativos")
    rows, total = scan_categories(args.submissions, args.min_comments, args.min_post_length)
    save_catalog(rows, total, args)


if __name__ == "__main__":
    main()
