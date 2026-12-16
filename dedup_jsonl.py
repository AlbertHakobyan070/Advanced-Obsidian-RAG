"""
dedup_jsonl.py — Remove duplicate doc_id lines from a chunks JSONL file, replacing it.

ChromaDB's upsert rejects a batch containing two records with the same id.
`index --append` now dedupes by doc_id itself (Embedder.append_indexes keeps
the first occurrence), so this is only needed to clean the FILE. It keeps the
first occurrence of each doc_id and drops the rest.

    python dedup_jsonl.py data/lecture_chunks.jsonl

Reads the whole file into memory and writes the result to a temp file beside it,
which then replaces it (src.utils.atomic_io.atomic_open), so a crash mid-write
leaves the original as it was. The file is never truncated to be written over:
when the replace is refused (Windows refuses it while another program holds the
file open), it raises, the original stays as it was, and the deduped copy is kept
at the temp path the error names.
"""
import json
import sys
from pathlib import Path

from src.utils.atomic_io import atomic_open

def main():
    if len(sys.argv) != 2:
        print("usage: python dedup_jsonl.py <path-to.jsonl>")
        sys.exit(1)
    path = Path(sys.argv[1])
    lines = path.read_text(encoding="utf-8").split("\n")
    seen, kept, dupes = set(), [], 0
    for line in lines:
        if not line.strip():
            continue
        rec = json.loads(line)
        did = rec.get("doc_id") or rec.get("id")
        if did is None:
            # no stable id -> can't judge duplication; keep the record
            kept.append(line)
            continue
        if did in seen:
            dupes += 1
            continue
        seen.add(did)
        kept.append(line)
    with atomic_open(path, "w", encoding="utf-8") as f:     # newline=None as before: the same bytes
        f.write("\n".join(kept) + "\n")
    print(f"{path.name}: kept {len(kept)}, removed {dupes} duplicate(s)")

if __name__ == "__main__":
    main()
