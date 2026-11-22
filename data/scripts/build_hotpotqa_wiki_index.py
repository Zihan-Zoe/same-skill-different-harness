#!/usr/bin/env python3
"""Build a frozen SQLite FTS5 index from the official HotpotQA Wikipedia abstracts."""

from __future__ import annotations

import argparse
import bz2
import hashlib
import json
import re
import sqlite3
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ARCHIVE = REPO / "data/hotpotqa_official/enwiki-20171001-pages-meta-current-withlinks-abstracts.tar.bz2"
OUTPUT = REPO / "data/hotpotqa_official/hotpotqa_wikipedia_2017_abstracts.sqlite"
EXPECTED_MD5 = "01edf64cd120ecc03a2745352779514c"


def file_digest(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def plain(value) -> str:
    if isinstance(value, str): return value
    if isinstance(value, list): return " ".join(plain(x) for x in value)
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=OUTPUT); args = parser.parse_args()
    digest = file_digest(args.archive, "md5")
    if digest != EXPECTED_MD5: raise RuntimeError(f"archive MD5 mismatch: {digest}")
    if args.output.exists(): raise RuntimeError(f"refusing to overwrite {args.output}")
    db = sqlite3.connect(args.output); db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE documents (rowid INTEGER PRIMARY KEY, title TEXT UNIQUE, text TEXT)")
    db.execute("CREATE VIRTUAL TABLE search USING fts5(title, text, content='documents', content_rowid='rowid')")
    count = 0
    with tarfile.open(args.archive, "r:bz2") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".bz2"): continue
            stream = archive.extractfile(member)
            if stream is None: continue
            for line in bz2.decompress(stream.read()).splitlines():
                row = json.loads(line); title = str(row["title"]); text = plain(row.get("text", []))
                text = re.sub(r"<[^>]+>", "", text).strip()
                if not text: continue
                cursor = db.execute("INSERT OR IGNORE INTO documents(title,text) VALUES (?,?)", (title, text))
                if cursor.rowcount:
                    rowid = cursor.lastrowid
                    db.execute("INSERT INTO search(rowid,title,text) VALUES (?,?,?)", (rowid, title, text)); count += 1
                if count % 10000 == 0: db.commit(); print(f"indexed {count}", flush=True)
    db.commit(); db.execute("INSERT INTO search(search) VALUES ('optimize')"); db.commit(); db.close()
    manifest = {"documents": count, "archive": str(args.archive), "archive_md5": digest,
                "index": str(args.output), "index_sha256": file_digest(args.output, "sha256"),
                "retrieval": "SQLite FTS5 BM25", "gold_titles_used": False}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2)); return 0


if __name__ == "__main__": raise SystemExit(main())
