"""Shared prompt format for teacher (Claude) and student (local LoRA model).

The teacher and the student must see exactly the same input: the student learns
to map *this* prompt to the teacher's answer. So the system prompt, the way the
retrieved articles are laid out and the citation format all live here.

Citation format: a local model has no Citations API, so the answer cites inline
with the article's short citation in square brackets, e.g. "[İşK m.15]", and
quotes the law in straight double quotes. Both are checkable mechanically:
every bracket must name an article that was in the context, every quote must
occur in the article it is attributed to.
"""

import json
import os
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAG_DIR = Path(os.environ.get("MEVZUAT_RAG_DIR", ROOT.parent / "mevzuat-rag"))
ARTICLES_FILE = RAG_DIR / "data" / "articles.jsonl"
EVAL_QUESTIONS = RAG_DIR / "eval" / "questions.jsonl"

NOT_FOUND = "Verilen kanun maddelerinde bu sorunun cevabı yok."
ARTICLE_CHAR_CAP = 2500  # p99 article length is ~2.7k chars; keeps prompts < ~5k tokens

SYSTEM = f"""Sen Türk mevzuatı hakkında soruları cevaplayan bir asistansın.
Sana bir arama sisteminin bulduğu kanun maddeleri ve kullanıcının sorusu verilir.

Kurallar:
- SADECE verilen maddelere dayanarak cevap ver. Kendi bilgini ekleme.
- Her cümlenin sonunda dayandığı maddeyi köşeli parantez içinde yaz, örnek: [İşK m.15].
  Yalnızca verilen maddelerin başlığındaki kısaltmayı kullan; her parantezde tek madde.
- Önemli ifadeleri madde metninden kısa, birebir alıntıyla "çift tırnak" içinde ver.
- Maddeler soruyu cevaplamıyorsa tahmin yürütme, yalnızca şunu yaz: {NOT_FOUND}
- Kısmen cevaplıyorsa cevaplanan kısmı ver, eksik kalanı açıkça söyle.
- Madde bir tutarın veya sürenin başka bir makamca değiştirilebileceğini söylüyorsa,
  güncel değerin farklı olabileceğini belirt.
- Kısa ve sade Türkçe yaz, 2-5 cümle."""


@lru_cache(maxsize=1)
def articles() -> dict[str, dict]:
    with ARTICLES_FILE.open(encoding="utf-8") as f:
        return {a["id"]: a for a in map(json.loads, f)}


def article_text(a: dict) -> str:
    text = "\n".join(a["paragraphs"])
    if len(text) > ARTICLE_CHAR_CAP:
        text = text[:ARTICLE_CHAR_CAP].rsplit(" ", 1)[0] + " […]"
    return text


def article_title(a: dict) -> str:
    # "TTK m.18 - İŞ KANUNU / ... / Amaç ve kapsam": keep only the last title segment
    title = a["title"].split(" / ")[-1] if a["title"] else ""
    return f"{a['citation']} ({a['law_name']})" + (f" - {title}" if title else "")


def user_prompt(question: str, article_ids: list[str]) -> str:
    """Articles first, question last (the documented order for long context)."""
    blocks = []
    for n, aid in enumerate(article_ids, start=1):
        a = articles()[aid]
        blocks.append(f"### Madde {n}: {article_title(a)}\n{article_text(a)}")
    return "\n\n".join(blocks) + f"\n\n### Soru\n{question}"


def messages(question: str, article_ids: list[str], answer: str | None = None) -> list[dict]:
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_prompt(question, article_ids)},
    ]
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
    return msgs


# --- checking an answer --------------------------------------------------------------

BRACKET = re.compile(r"\[([^\[\]\n]{2,40})\]")
QUOTE = re.compile(r'"([^"\n]{8,})"')


def cited(answer: str) -> list[str]:
    out = []
    for m in BRACKET.finditer(answer):
        for part in re.split(r"[;,]\s*", m.group(1)):
            if part.strip():
                out.append(part.strip())
    return out


def is_refusal(answer: str) -> bool:
    return NOT_FOUND in answer and not cited(answer)


def check(answer: str, article_ids: list[str]) -> dict:
    """Mechanical checks; correctness of the content still needs a judge or a human."""
    by_cite = {articles()[a]["citation"]: "\n".join(articles()[a]["paragraphs"]) for a in article_ids}
    cites = cited(answer)
    grounded = [c for c in cites if c in by_cite]
    # Lenient: "İşK m.17 a" / "KVKK m.11/a" point inside a retrieved article (a sub-clause),
    # not at an invented one. Strict grounding still counts them as format errors.
    in_article = [
        c for c in cites
        if c in by_cite or any(c.startswith(x) and not c[len(x)].isdigit() for x in by_cite if len(c) > len(x))
    ]
    quotes = QUOTE.findall(answer)
    context = "\n".join(by_cite.values())
    # whitespace- and case-insensitive (a quote may start mid-sentence: "Alt işveren" -> "alt işveren");
    # Turkish İ/I must be mapped by hand, str.lower() turns "İ" into "i̇"
    norm = lambda s: re.sub(r"\s+", " ", s.replace("İ", "i").replace("I", "ı")).strip().lower()  # noqa: E731
    real_quotes = [q for q in quotes if norm(q) in norm(context)]
    return {
        "refusal": is_refusal(answer),
        "citations": cites,
        "all_citations_grounded": len(grounded) == len(cites),
        "all_citations_in_context_articles": len(in_article) == len(cites),
        "has_citation": bool(cites),
        "quotes": len(quotes),
        "quotes_real": len(real_quotes),
    }
