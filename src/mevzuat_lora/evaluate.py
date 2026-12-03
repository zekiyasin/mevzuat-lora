"""Step 5: compare base model, LoRA model and Claude on the same retrieved contexts.

Two sets:
  eval  - mevzuat-rag's 35 hand-verified questions (31 answerable, 4 out of scope),
          with production retrieval (query rewrite + dense). None of their gold
          articles was used to generate training data.
  test  - synthetic questions about held-out articles (never seen in training),
          gold = the article the question was written from, when it was retrieved.

Mechanical metrics (no judge needed):
  format_ok      the answer cites at least one article, or is the exact refusal sentence
  answered       answerable question, not refused
  cites_gold     cites the gold article
  grounded       every [citation] names an article that was actually in the context
  quotes_real    share of "quotes" that occur verbatim in the context
  refused        out-of-scope question refused (eval) / refusal agrees with teacher (test)

Run:
  uv run python -m mevzuat_lora.evaluate --system base
  uv run python -m mevzuat_lora.evaluate --system lora --adapter adapters/qwen3-4b
  uv run python -m mevzuat_lora.evaluate --system claude
"""

import argparse
import json
import re
import time
from pathlib import Path

from mevzuat_lora.common import DATA, articles, check, messages

BASE_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
RESULTS = DATA.parent / "results"


def load_set(name: str) -> list[dict]:
    if name == "eval":
        rows = [json.loads(line) for line in (DATA / "contexts-eval.jsonl").open(encoding="utf-8")]
        return [{"qid": r["qid"], "question": r["question"], "articles": r["articles"], "gold": r["gold"],
                 "answerable": bool(r["gold"])} for r in rows]
    rows = [json.loads(line) for line in (DATA / "test.jsonl").open(encoding="utf-8")]
    out = []
    for r in rows:
        src = r["source"]
        gold = [articles()[src]["citation"]] if src and src in r["articles"] else []
        out.append({"qid": r["qid"], "question": r["question"], "articles": r["articles"], "gold": gold,
                    "answerable": bool(gold), "teacher_answer": r["teacher_answer"]})
    return out


class LocalModel:
    def __init__(self, adapter: str | None, model: str = BASE_MODEL):
        from mlx_lm import load
        from mlx_lm.sample_utils import make_sampler

        self.model, self.tok = load(model, adapter_path=adapter)
        self.sampler = make_sampler(temp=0.0)  # greedy: deterministic, comparable runs

    def answer(self, q: dict) -> tuple[str, dict]:
        from mlx_lm import stream_generate

        prompt = self.tok.apply_chat_template(messages(q["question"], q["articles"]), add_generation_prompt=True)
        text, last, t0 = "", None, time.perf_counter()
        for resp in stream_generate(self.model, self.tok, prompt, max_tokens=700, sampler=self.sampler):
            text += resp.text
            last = resp
        # The chat template puts an empty "<think></think>" in front of assistant turns, so
        # the fine-tuned model learned to emit it; it carries no content, drop it.
        text = re.sub(r"^<think>\s*</think>\s*", "", text.strip())
        return text, {"seconds": time.perf_counter() - t0, "prompt_tokens": last.prompt_tokens,
                              "output_tokens": last.generation_tokens, "tps": last.generation_tps,
                              "peak_gb": last.peak_memory}


class Claude:
    def __init__(self):
        from mevzuat_lora.claude import MODEL, client

        self.client, self.model = client(), MODEL

    def answer(self, q: dict) -> tuple[str, dict]:
        from mevzuat_lora.claude import text_of
        from mevzuat_lora.common import SYSTEM, user_prompt

        t0 = time.perf_counter()
        r = self.client.messages.create(
            model=self.model, max_tokens=4000, system=SYSTEM, output_config={"effort": "medium"},
            messages=[{"role": "user", "content": user_prompt(q["question"], q["articles"])}],
        )
        return text_of(r), {"seconds": time.perf_counter() - t0, "prompt_tokens": r.usage.input_tokens,
                            "output_tokens": r.usage.output_tokens}


def score(rows: list[dict], set_name: str) -> dict:
    ans = [r for r in rows if r["answerable"]]
    un = [r for r in rows if not r["answerable"]]
    pct = lambda n, d: round(n / d, 3) if d else None  # noqa: E731
    quotes = sum(r["check"]["quotes"] for r in rows)
    m = {
        "n": len(rows),
        "format_ok": pct(sum(r["check"]["refusal"] or r["check"]["has_citation"] for r in rows), len(rows)),
        "answered": pct(sum(not r["check"]["refusal"] for r in ans), len(ans)),
        "cites_gold": pct(sum(bool(set(r["check"]["citations"]) & set(r["gold"])) for r in ans), len(ans)),
        "grounded": pct(sum(r["check"]["all_citations_grounded"] for r in rows), len(rows)),
        "grounded_lenient": pct(sum(r["check"]["all_citations_in_context_articles"] for r in rows), len(rows)),
        "quotes_real": pct(sum(r["check"]["quotes_real"] for r in rows), quotes),
        "mean_seconds": round(sum(r["stats"]["seconds"] for r in rows) / len(rows), 2),
    }
    if set_name == "eval":
        m["refused_out_of_scope"] = pct(sum(r["check"]["refusal"] for r in un), len(un))
    else:
        agree = sum(r["check"]["refusal"] == check(r["teacher_answer"], r["articles"])["refusal"] for r in rows)
        m["refusal_agrees_with_teacher"] = pct(agree, len(rows))
    return m


def rescore(path: Path) -> None:
    """Re-run the mechanical checks on saved answers (after a metric change), no generation."""
    set_name = path.name.split("-")[0]
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    for r in rows:
        r["check"] = check(r["answer"], r["articles"])
    print(path.name, json.dumps(score(rows, set_name), ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescore", type=Path, nargs="*")
    ap.add_argument("--system", choices=["base", "lora", "claude"])
    ap.add_argument("--adapter", default="adapters/qwen3-4b")
    ap.add_argument("--sets", default="eval,test")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--model", default=BASE_MODEL, help="local model path, e.g. fused/qwen3-4b-mevzuat")
    ap.add_argument("--tag", help="output name suffix, e.g. a checkpoint number")
    args = ap.parse_args()
    if args.rescore:
        for p in args.rescore:
            rescore(p)
        return

    runner = Claude() if args.system == "claude" else LocalModel(args.adapter if args.system == "lora" else None, args.model)
    RESULTS.mkdir(exist_ok=True)
    name = args.system + (f"-{args.tag}" if args.tag else "")
    summary = {}
    for set_name in args.sets.split(","):
        qs = load_set(set_name)[: args.limit]
        rows = []
        for i, q in enumerate(qs, 1):
            text, stats = runner.answer(q)
            c = check(text, q["articles"])
            rows.append({**q, "answer": text, "check": c, "stats": stats})
            hit = "∅" if c["refusal"] else ("✓" if set(c["citations"]) & set(q["gold"]) else "✗")
            print(f"{hit} [{i}/{len(qs)}] {q['qid']:24} {stats['seconds']:5.1f}s  {text[:70]!r}", flush=True)
        out = RESULTS / f"{set_name}-{name}.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary[set_name] = score(rows, set_name)
        print(set_name, json.dumps(summary[set_name], ensure_ascii=False))
    (RESULTS / f"summary-{name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
