#!/usr/bin/env python3
"""Extrae publicaciones y comentarios de volcados de Reddit (JSONL + Zstandard).

Ejemplo:
    python extract_reddit_dump.py \
        --submissions data/RS_2025.zst --comments data/RC_2025.zst \
        --subreddits europe science --posts-per-subreddit 5 \
        --comments-per-post 10 --output-dir corpus

Por defecto se recorre cada volcado completo para realizar un muestreo
aleatorio reproducible. Con --fast se detiene la lectura cuando se alcanza
el cupo solicitado (la selección deja de ser aleatoria uniforme).
Opcionalmente, --comments-archive y --comments-index permiten recuperar
comentarios mediante acceso directo por hilo, sin leer RC completo.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import zstandard as zstd
from tqdm import tqdm


# -----------------------------------------------------------------------------
# 1. Lectura y validación de registros
# -----------------------------------------------------------------------------
def read_zst_jsonl(path: Path, show_progress: bool = True):
    """Lee un .zst línea por línea, sin descomprimirlo entero en memoria.

    tqdm contabiliza bytes *comprimidos* leídos del fichero. Una línea del
    JSONL corresponde a una publicación o a un comentario de Reddit.
    """
    with path.open("rb") as source:
        with tqdm.wrapattr(
            source, "read", total=path.stat().st_size,
            desc=path.name, unit="B", unit_scale=True, unit_divisor=1024,
            disable=not show_progress,
        ) as tracked:
            with zstd.ZstdDecompressor().stream_reader(tracked) as decompressed:
                with io.TextIOWrapper(decompressed, encoding="utf-8", errors="replace") as lines:
                    for line_number, line in enumerate(lines, start=1):
                        if not line.strip():
                            continue
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            tqdm.write(f"Aviso: JSON incorrecto en {path.name}, línea {line_number}")
                            continue
                        if isinstance(record, dict):
                            yield record


def valid_text(value: object, minimum_length: int) -> bool:
    """Descarta textos vacíos, borrados, demasiado cortos o solo con una URL."""
    if not isinstance(value, str):
        return False
    text = value.strip()
    if len(text) < minimum_length or text.lower() in {"[deleted]", "[removed]"}:
        return False
    return not (text.startswith(("http://", "https://")) and len(text.split()) == 1)


def to_iso_date(timestamp: object) -> str | None:
    """Convierte un timestamp Unix a una fecha legible en UTC."""
    try:
        return datetime.fromtimestamp(float(timestamp), tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def reservoir_sample(items: list, item: dict, seen: int, limit: int, rng: random.Random):
    """Mantiene una muestra uniforme de tamaño 'limit' tras ver 'seen' elementos."""
    if len(items) < limit:
        items.append(item)
    else:
        index = rng.randrange(seen)
        if index < limit:
            items[index] = item


# -----------------------------------------------------------------------------
# 2. Selección de publicaciones (RS)
# -----------------------------------------------------------------------------
def select_submissions(args):
    """Selecciona publicaciones para cada subreddit solicitado."""
    names = {name.removeprefix("r/").casefold(): name.removeprefix("r/")
             for name in args.subreddits}
    selected = {name: [] for name in names}
    eligible_counts = defaultdict(int)
    rng = random.Random(args.seed)

    print("1/2 · Seleccionando publicaciones (RS)...", flush=True)
    with closing(read_zst_jsonl(args.submissions, not args.no_progress)) as records:
        for post in records:
            subreddit = str(post.get("subreddit", "")).casefold()
            if subreddit not in selected or not post.get("id"):
                continue

            title = post.get("title", "")
            body = post.get("selftext", "")
            if not (valid_text(title, args.min_post_length)
                    or valid_text(body, args.min_post_length)):
                continue
            if post.get("over_18"):
                continue
            try:
                if int(post.get("num_comments") or 0) < args.min_comments:
                    continue
            except (ValueError, TypeError):
                continue

            entry = {
                "id": str(post["id"]),
                "subreddit": str(post.get("subreddit")),
                "title": title if isinstance(title, str) else "",
                "selftext": body if isinstance(body, str) else "",
                "score": post.get("score"),
                "num_comments": post.get("num_comments"),
                "created_utc": post.get("created_utc"),
                "created_datetime": to_iso_date(post.get("created_utc")),
                "comments": [],
            }
            if args.include_authors:
                entry["author"] = post.get("author")

            eligible_counts[subreddit] += 1
            reservoir_sample(selected[subreddit], entry, eligible_counts[subreddit],
                             args.posts_per_subreddit, rng)

            # El modo rápido se detiene en cuanto hay suficientes publicaciones.
            if args.fast and all(len(posts) == args.posts_per_subreddit
                                 for posts in selected.values()):
                break

    return names, selected, eligible_counts


# -----------------------------------------------------------------------------
# 3. Asociación de comentarios (RC)
# -----------------------------------------------------------------------------
def attach_comments(args, selected):
    """Localiza los comentarios cuyo link_id apunta a una publicación seleccionada."""
    # En el dump RC, link_id = "t3_" + id de la publicación del dump RS.
    posts_by_link_id = {
        f"t3_{post['id']}": post
        for posts in selected.values() for post in posts
    }
    if not posts_by_link_id:
        raise SystemExit("No hay publicaciones que cumplan los filtros indicados.")

    print(f"2/2 · Buscando comentarios (RC) de {len(posts_by_link_id)} publicaciones...",
          flush=True)
    valid_counts = defaultdict(int)
    rng = random.Random(args.seed + 1)

    with closing(read_zst_jsonl(args.comments, not args.no_progress)) as records:
        for comment in records:
            link_id = comment.get("link_id")
            if link_id not in posts_by_link_id:
                continue
            if comment.get("over_18") or not valid_text(
                comment.get("body"), args.min_comment_length
            ):
                continue

            entry = {
                "id": comment.get("id"),
                "parent_id": comment.get("parent_id"),
                "body": comment["body"],
                "score": comment.get("score"),
                "created_utc": comment.get("created_utc"),
                "created_datetime": to_iso_date(comment.get("created_utc")),
                "is_submitter": comment.get("is_submitter"),
            }
            if args.include_authors:
                entry["author"] = comment.get("author")

            valid_counts[link_id] += 1
            reservoir_sample(posts_by_link_id[link_id]["comments"], entry,
                             valid_counts[link_id], args.comments_per_post, rng)

            # Puede que algunos hilos no tengan suficientes comentarios válidos;
            # en ese caso también --fast necesitará recorrer todo el fichero RC.
            if args.fast and all(len(post["comments"]) == args.comments_per_post
                                 for post in posts_by_link_id.values()):
                break


# -----------------------------------------------------------------------------
# 3b. Consulta directa de comentarios agrupados por hilo
# -----------------------------------------------------------------------------
class LimitedReader(io.RawIOBase):
    """Expone únicamente una sección de un archivo binario, sin copiarla a RAM."""

    def __init__(self, source, length):
        self.source = source
        self.remaining = length

    def readable(self):
        return True

    def readinto(self, buffer):
        if self.remaining <= 0:
            return 0
        data = self.source.read(min(len(buffer), self.remaining))
        n = len(data)
        buffer[:n] = data
        self.remaining -= n
        return n


def locate_threads(index_path: Path, targets: set[str]):
    """Recorre una sola vez el índice TSV y extrae las posiciones solicitadas."""
    found = {}
    with index_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"link_id", "offset_bytes", "length_bytes", "comment_count"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Formato de índice inesperado: {reader.fieldnames}")
        for row in reader:
            link_id = row["link_id"]
            if link_id in targets:
                found[link_id] = (
                    int(row["offset_bytes"]),
                    int(row["length_bytes"]),
                    int(row["comment_count"]),
                )
                if len(found) == len(targets):
                    break
    return found


def attach_comments_indexed(args, selected):
    """Recupera solo los frames zstd de las publicaciones seleccionadas."""
    posts_by_link_id = {
        f"t3_{post['id']}": post
        for posts in selected.values() for post in posts
    }
    if not posts_by_link_id:
        raise SystemExit("No hay publicaciones que cumplan los filtros indicados.")

    print(f"2/2 · Buscando comentarios mediante índice para {len(posts_by_link_id)} publicaciones...",
          flush=True)
    locations = locate_threads(args.comments_index, set(posts_by_link_id))
    print(f"  Hilos localizados: {len(locations)}/{len(posts_by_link_id)}", flush=True)
    valid_counts = defaultdict(int)
    rng = random.Random(args.seed + 1)

    total_threads = len(locations)
    progress_step = max(1, total_threads // 100)

    with args.comments_archive.open("rb") as archive:
        for thread_number, (link_id, (offset, length, expected)) in enumerate(
            locations.items(), start=1
        ):
            if offset < 0 or length <= 0:
                raise ValueError(f"Offset o longitud incorrectos para {link_id}")
            archive.seek(offset)
            limited = io.BufferedReader(LimitedReader(archive, length), buffer_size=1024 * 1024)
            processed = 0
            with zstd.ZstdDecompressor().stream_reader(limited) as decompressed:
                with io.TextIOWrapper(decompressed, encoding="utf-8", errors="replace") as lines:
                    for line in lines:
                        if not line.strip():
                            continue
                        comment = json.loads(line)
                        processed += 1
                        if comment.get("link_id") != link_id:
                            raise ValueError(f"Índice incorrecto: esperado {link_id}")
                        if comment.get("over_18") or not valid_text(
                            comment.get("body"), args.min_comment_length
                        ):
                            continue
                        entry = {
                            "id": comment.get("id"),
                            "parent_id": comment.get("parent_id"),
                            "body": comment["body"],
                            "score": comment.get("score"),
                            "created_utc": comment.get("created_utc"),
                            "created_datetime": to_iso_date(comment.get("created_utc")),
                            "is_submitter": comment.get("is_submitter"),
                        }
                        if args.include_authors:
                            entry["author"] = comment.get("author")
                        valid_counts[link_id] += 1
                        reservoir_sample(posts_by_link_id[link_id]["comments"], entry,
                                         valid_counts[link_id], args.comments_per_post, rng)
                        if args.fast and len(posts_by_link_id[link_id]["comments"]) == args.comments_per_post:
                            # En modo fast basta con los primeros comentarios válidos del hilo.
                            break

            if not args.fast and processed != expected:
                raise ValueError(f"Hilo incompleto {link_id}: {processed} != {expected}")

            if thread_number % progress_step == 0 or thread_number == total_threads:
                print(
                    f"Hilos procesados: {thread_number}/{total_threads}",
                    flush=True
                )

# -----------------------------------------------------------------------------
# 4. Exportación de corpus y estadísticas
# -----------------------------------------------------------------------------
def save_corpus(args, names, selected, eligible_counts):
    """Genera un JSON por subreddit y un resumen statistics.json."""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    statistics = {}

    for subreddit, posts in selected.items():
        # Orden estable: facilita comparar los resultados entre ejecuciones.
        posts.sort(key=lambda post: (post.get("created_utc") or 0, post["id"]))
        for post in posts:
            post["comments"].sort(
                key=lambda comment: (comment.get("created_utc") or 0,
                                     str(comment.get("id") or ""))
            )

        total_comments = sum(len(post["comments"]) for post in posts)
        result = {
            "subreddit": names[subreddit],
            "extraction_date": datetime.now(timezone.utc).isoformat(),
            "seed": args.seed,
            "num_submissions": len(posts),
            "total_comments": total_comments,
            "submissions": posts,
        }
        output_path = args.output_dir / f"{names[subreddit]}.json"
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        statistics[names[subreddit]] = {
            "eligible_submissions": eligible_counts[subreddit],
            "selected_submissions": len(posts),
            "comments": total_comments,
            "posts_without_comments": sum(not post["comments"] for post in posts),
        }
        print(f"  {output_path}: {len(posts)} publicaciones, {total_comments} comentarios")

    (args.output_dir / "statistics.json").write_text(
        json.dumps(statistics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Terminado. Revisa statistics.json y la calidad de los textos extraídos.")


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--submissions", type=Path, required=True, help="Ruta al volcado RS")
    parser.add_argument("--comments", type=Path, help="Ruta al volcado RC (modo convencional)")
    parser.add_argument("--comments-archive", type=Path, help="Archivo comprimido por hilos")
    parser.add_argument("--comments-index", type=Path, help="Índice TSV de los hilos")
    parser.add_argument("--subreddits", nargs="+", required=True, help="Nombres sin r/")
    parser.add_argument("--posts-per-subreddit", type=int, default=20)
    parser.add_argument("--comments-per-post", type=int, default=25)
    parser.add_argument("--min-comments", type=int, default=25,
                        help="Mínimo declarado en la publicación (no garantiza recuperarlos)")
    parser.add_argument("--min-post-length", type=int, default=40)
    parser.add_argument("--min-comment-length", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("corpus"))
    parser.add_argument("--fast", action="store_true",
                        help="Detener la lectura al completar los cupos (muestra sesgada)")
    parser.add_argument("--no-progress", action="store_true", help="Ocultar barras de progreso")
    parser.add_argument("--include-authors", action="store_true",
                        help="Incluir nombres de usuario públicos en el JSON")
    args = parser.parse_args()

    if min(args.posts_per_subreddit, args.comments_per_post, args.min_comments) < 1:
        parser.error("Las cantidades de publicaciones y comentarios deben ser positivas")
    if min(args.min_post_length, args.min_comment_length) < 0:
        parser.error("Las longitudes mínimas no pueden ser negativas")
    if len({s.removeprefix("r/").casefold() for s in args.subreddits}) != len(args.subreddits):
        parser.error("Hay nombres de subreddit duplicados")
    if bool(args.comments_archive) != bool(args.comments_index):
        parser.error("--comments-archive y --comments-index deben utilizarse juntos")
    if not args.comments_archive and args.comments is None:
        parser.error("Indica --comments o bien --comments-archive y --comments-index")
    paths = [args.submissions]
    if args.comments_archive:
        paths.extend([args.comments_archive, args.comments_index])
    else:
        paths.append(args.comments)
    for path in paths:
        if not path.is_file():
            parser.error(f"No existe el fichero de entrada: {path}")
    return args


def main():
    args = parse_args()
    names, selected, eligible_counts = select_submissions(args)
    if args.comments_archive:
        attach_comments_indexed(args, selected)
    else:
        attach_comments(args, selected)
    save_corpus(args, names, selected, eligible_counts)


if __name__ == "__main__":
    main()
 