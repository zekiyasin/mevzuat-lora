"""Step 3: Claude (the teacher) answers every question; filtered answers become SFT data.

This is distillation: the student never sees a human-written answer, it learns to
reproduce what Claude does with the same retrieved articles. So the teacher's
answers are filtered before training, with the same mechanical checks the eval uses:
  - every [citation] must name an article that was in the context,
  - every "quote" must occur verbatim in the context,
  - an answer must cite at least one article, or be exactly the refusal sentence.
Bad examples would be learned just as faithfully as good ones.

Output (mlx-lm chat format, {"messages": [...]}):
  data/sft/train.jsonl, data/sft/valid.jsonl  - for training
  data/test.jsonl                             - held-out articles, with teacher answers as reference

Run: uv run python -m mevzuat_lora.teacher data/contexts.jsonl
"""

import argparse
import json
import random
from pathlib import Path

from mevzuat_lora.claude import MODEL, run_batch, text_of
from mevzuat_lora.common import DATA, SYSTEM, check, messages, user_prompt

VALID_FRACTION = 0.05


def keep(answer: str, article_ids: list[str]) -> tuple[bool, str]:
    c = check(answer, article_ids)
    if c["refusal"]:
        return True, "refusal"
    if not c["has_citation"]:
        return False, "no citation"
    if not c["all_citations_grounded"]:
        return False, "citation not in context"
    if c["quotes"] != c["quotes_real"]:
        return False, "quote not verbatim"
    return True, "answer"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("contexts", type=Path)
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.contexts.open(encoding="utf-8")]
    pilot = "pilot" in args.contexts.name

    reqs = {
        r["qid"].replace(":", "__"): {  # custom_id allows [a-zA-Z0-9_-] only
            "model": MODEL,
            "max_tokens": 4000,
            "system": SYSTEM,
            "messages": [{"role": "user", "content": user_prompt(r["question"], r["articles"])}],
            "output_config": {"effort": "medium"},
        }
        for r in rows
    }
    reqs = {k.replace("ı", "i").replace("ş", "s").replace("İ", "I"): v for k, v in reqs.items()}
    results = run_batch("teacher-pilot" if pilot else "teacher", reqs)

    rng = random.Random(5)
    train, valid, test, reasons = [], [], [], {}
    for r in rows:
        cid = r["qid"].replace(":", "__").replace("ı", "i").replace("ş", "s").replace("İ", "I")
        if cid not in results:
            reasons["batch failed"] = reasons.get("batch failed", 0) + 1
            continue
        answer = text_of(results[cid])
        ok, why = keep(answer, r["articles"])
        reasons[why] = reasons.get(why, 0) + 1
        if not ok:
            continue
        if r["split"] == "test":
            test.append({**r, "teacher_answer": answer})
        else:
            ex = {"messages": messages(r["question"], r["articles"], answer)}
            (valid if rng.random() < VALID_FRACTION else train).append(ex)

    print("teacher answers:", reasons)
    suffix = "-pilot" if pilot else ""
    sft = DATA / f"sft{suffix}"
    sft.mkdir(parents=True, exist_ok=True)
    for name, data in (("train", train), ("valid", valid)):
        with (sft / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for ex in data:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    with (DATA / f"test{suffix}.jsonl").open("w", encoding="utf-8") as f:
        for ex in test:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"train {len(train)} · valid {len(valid)} · test {len(test)}  (system prompt {len(SYSTEM)} chars)")


if __name__ == "__main__":
    main()
