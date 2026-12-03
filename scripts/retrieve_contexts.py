"""Step 2: retrieve the top-k articles for every question with mevzuat-rag's search.

Runs inside mevzuat-rag's environment (it needs pgvector + bge-m3):
  uv run --project ../mevzuat-rag python scripts/retrieve_contexts.py data/questions.jsonl

Training/test questions: dense search (free, no API call).
mevzuat-rag eval questions: the production retrieval (Claude query rewrite + dense),
read from mevzuat-rag's rewrite cache, so the student and Claude see the same articles.

Refusal training: for ~12% of answerable train questions whose source article was
retrieved, the source is dropped and the 6th hit takes its place. The teacher then
has to notice that the answer is missing instead of answering from a neighbour.
"""

import json
import os
import random
import sys
from pathlib import Path

SRC = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None  # before chdir
RAG = Path(__file__).resolve().parents[1].parent / "mevzuat-rag"
os.chdir(RAG)  # mevzuat-rag resolves its data/ and eval/cache paths relative to cwd
sys.path.insert(0, str(RAG / "src"))

from mevzuat_rag.search import rewritten_search, vector_search  # noqa: E402

K = 5
DROP_SOURCE = 0.12


def main() -> None:
    src = SRC
    out_dir = Path(__file__).resolve().parents[1] / "data"
    rng = random.Random(3)

    if src is None:  # the mevzuat-rag eval set
        rows = [json.loads(line) for line in open("eval/questions.jsonl", encoding="utf-8")]
        out = out_dir / "contexts-eval.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for q in rows:
                hits = rewritten_search(q["question"], K)
                f.write(json.dumps({"qid": q["id"], "question": q["question"], "gold": q["gold"],
                                    "articles": [h.article_id for h in hits]}, ensure_ascii=False) + "\n")
        print(f"wrote {len(rows)} -> {out}")
        return

    rows = [json.loads(line) for line in src.open(encoding="utf-8")]
    out = out_dir / src.name.replace("questions", "contexts")
    stats = {"source_in_topk": 0, "dropped": 0, "answerable": 0}
    with out.open("w", encoding="utf-8") as f:
        for n, q in enumerate(rows, 1):
            ids = [h.article_id for h in vector_search(q["question"], K + 1)]
            top, spare = ids[:K], ids[K:]
            dropped = False
            if q["source"]:
                stats["answerable"] += 1
                if q["source"] in top:
                    stats["source_in_topk"] += 1
                    if q["split"] == "train" and spare and rng.random() < DROP_SOURCE:
                        top = [a for a in top if a != q["source"]] + spare[:1]
                        dropped = True
                        stats["dropped"] += 1
            f.write(json.dumps({**q, "articles": top, "source_dropped": dropped}, ensure_ascii=False) + "\n")
            if n % 200 == 0:
                print(f"  {n}/{len(rows)}", flush=True)
    print(f"wrote {len(rows)} -> {out}  {stats}")


if __name__ == "__main__":
    main()
