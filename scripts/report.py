"""Rebuild the README's results tables from the saved answers in results/ (no model calls).

Run: uv run python scripts/report.py
"""

import json
from pathlib import Path

from mevzuat_lora.common import check
from mevzuat_lora.evaluate import RESULTS, score

MAIN = [("base", "Qwen3-4B base"), ("lora", "Qwen3-4B + LoRA"), ("claude", "Claude Opus 5.5 (teacher)")]
VARIANTS = [("lora-0000656", "1 epoch"), ("lora-0000984", "1.5 epochs"), ("lora", "2 epochs, adapter"),
            ("lora-fused", "2 epochs, fused → 4-bit"), ("lora-fused8", "2 epochs, fused → 8-bit")]
VARIANT_KEYS = [("format_ok", "Format"), ("grounded", "Grounded"), ("quotes_real", "Verbatim quotes"),
                ("cites_gold", "Gold cited"), ("answered", "Answered"), ("refused_out_of_scope", "Out-of-scope refused"),
                ("refusal_agrees_with_teacher", "Agrees with teacher"), ("tps", "tok/s")]
ROWS = {
    "eval": [("format_ok", "Follows the answer format"), ("grounded", "Every citation is a retrieved article"),
             ("quotes_real", "Quotes that are verbatim"), ("cites_gold", "Cites the gold article (answerable)"),
             ("answered", "Answers answerable questions"), ("refused_out_of_scope", "Refuses out-of-scope questions"),
             ("mean_seconds", "Seconds per answer")],
    "test": [("format_ok", "Follows the answer format"), ("grounded", "Every citation is a retrieved article"),
             ("quotes_real", "Quotes that are verbatim"), ("cites_gold", "Cites the gold article (answerable)"),
             ("answered", "Answers answerable questions"),
             ("refusal_agrees_with_teacher", "Refuse/answer decision agrees with teacher"),
             ("mean_seconds", "Seconds per answer")],
}


def fmt(key: str, v) -> str:
    if v is None:
        return "–"
    return f"{v:.1f}" if key == "mean_seconds" else f"{v * 100:.0f}%"


def load(set_name: str, sys_id: str) -> dict | None:
    path = RESULTS / f"{set_name}-{sys_id}.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    for r in rows:
        r["check"] = check(r["answer"], r["articles"])
    m = score(rows, set_name)
    if all("tps" in r["stats"] for r in rows):
        m["tps"] = round(sum(r["stats"]["tps"] for r in rows) / len(rows), 1)
    return m


def main() -> None:
    summary: dict = {}
    for set_name in ("eval", "test"):
        for sys_id, _ in MAIN + VARIANTS:
            if (m := load(set_name, sys_id)) is not None:
                summary.setdefault(set_name, {})[sys_id] = m
    for set_name in ("eval", "test"):
        cols = [(label, summary[set_name][s]) for s, label in MAIN if s in summary[set_name]]
        print(f"\n**{set_name} set (n={cols[0][1]['n']})**\n")
        print("| Metric | " + " | ".join(c[0] for c in cols) + " |")
        print("|---" * (len(cols) + 1) + "|")
        for key, label in ROWS[set_name]:
            print(f"| {label} | " + " | ".join(fmt(key, c[1].get(key)) for c in cols) + " |")
    print("\n**LoRA checkpoints and fusing** (eval / test)\n")
    print("| Variant | " + " | ".join(lbl for _, lbl in VARIANT_KEYS) + " |")
    print("|---" * (len(VARIANT_KEYS) + 1) + "|")
    for sys_id, label in VARIANTS:
        cells = []
        for key, _ in VARIANT_KEYS:
            e, t = summary["eval"][sys_id].get(key), summary["test"][sys_id].get(key)
            if key == "tps":
                cells.append(f"{t:.0f}" if t else "–")
            else:
                cells.append(" / ".join(fmt(key, v) for v in (e, t) if v is not None))
        print(f"| {label} | " + " | ".join(cells) + " |")
    (RESULTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
