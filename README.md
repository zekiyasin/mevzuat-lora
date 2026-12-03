# mevzuat-lora

A 4B model running locally on a laptop, fine-tuned with QLoRA to answer questions about Turkish law the way
[mevzuat-rag](https://github.com/zekiyasin/mevzuat-rag) does with Claude:
- it uses only the law articles the retriever found,
- it cites an article after every sentence and quotes the law verbatim,
- it says so when the articles don't answer the question.

The training data is **distilled from Claude Opus 5.5**. Claude wrote the questions and the reference
answers, and every answer was checked mechanically before it was trained on. Training and evaluation ran on
an Apple M4 Pro (24 GB) with [MLX](https://github.com/ml-explore/mlx-lm).

## Results

Every system got the same prompt and the same retrieved articles, with greedy decoding. All metrics are
mechanical: they are computed by code (`common.check`), with no LLM judge. So they measure **format,
grounding and refusal behavior, not legal correctness**.

**eval set (n=35)**

| Metric | Qwen3-4B base | Qwen3-4B + LoRA | Claude Opus 5.5 (teacher) |
|---|---|---|---|
| Follows the answer format | 94% | 100% | 100% |
| Every citation is a retrieved article | 80% | 100% | 100% |
| Quotes that are verbatim | 57% | 94% | 91% |
| Cites the gold article (answerable) | 81% | 84% | 100% |
| Answers answerable questions | 97% | 87% | 100% |
| Refuses out-of-scope questions | 50% | 100% | 100% |
| Seconds per answer | 4.3 | 6.3 | 4.5 |

**test set (n=122)**

| Metric | Qwen3-4B base | Qwen3-4B + LoRA |
|---|---|---|
| Follows the answer format | 97% | 100% |
| Every citation is a retrieved article | 90% | 99% |
| Quotes that are verbatim | 61% | 97% |
| Cites the gold article (answerable) | 89% | 94% |
| Answers answerable questions | 100% | 98% |
| Refuse/answer decision agrees with teacher | 88% | 91% |
| Seconds per answer | 4.1 | 5.1 |

**LoRA checkpoints and fusing** (eval / test)

| Variant | Format | Grounded | Verbatim quotes | Gold cited | Answered | Out-of-scope refused | Agrees with teacher | tok/s |
|---|---|---|---|---|---|---|---|---|
| 1 epoch | 100% / 100% | 100% / 100% | 96% / 95% | 81% / 82% | 87% / 86% | 100% | 79% | 60 |
| 1.5 epochs | 100% / 100% | 100% / 100% | 95% / 97% | 84% / 94% | 87% / 95% | 100% | 86% | 60 |
| 2 epochs, adapter | 100% / 100% | 100% / 99% | 94% / 97% | 84% / 94% | 87% / 98% | 100% | 91% | 60 |
| 2 epochs, fused → 4-bit | 91% / 95% | 97% / 98% | 67% / 82% | 90% / 91% | 100% / 99% | 75% | 89% | 84 |
| 2 epochs, fused → 8-bit | 100% / 100% | 100% / 100% | 96% / 95% | 84% / 96% | 87% / 98% | 100% | 91% | 50 |

**What the fine-tune changed**
- **Grounding.** The base model has a citation that doesn't name a retrieved article in 1 of 5 eval answers
  and 1 of 10 test answers, usually a sub-clause or an invented one. Only ~60% of its "quotes" actually occur
  in the law. After fine-tuning, the eval and test answers cite only retrieved articles except one test
  answer, and 94–97% of quotes are verbatim. That is on par with Claude.
- **Refusing.** Asked about traffic fines or taxes with only labor-law articles in context, the base model
  refuses in its own words: only 2 of its 4 refusals use the required sentence. On the test set it gives the
  refusal sentence for only 17 of the 42 questions whose source article was not retrieved. The fine-tuned
  model refuses all 4 out-of-scope eval questions with the exact sentence. It agrees with the teacher's
  answer-or-refuse decision on 91% of test questions; the base model agrees on 88%.

**Where it is worse: over-refusal.** On 4 of the 31 answerable eval questions the fine-tuned model says the
articles don't answer the question, even though the gold article was retrieved, in three cases in first place:
- adultery as a ground for divorce (TMK m.161)
- the legal marital property regime (TMK m.202)
- the 14-day return period for online purchases (TKHK m.48)
- the deadline for presenting a cheque (TTK m.796)

Claude answers all four. The base model answers three; it refuses the adultery one too.

All three checkpoints refuse exactly these four, so the cause is not overtraining. It most likely lies in
the training mix. 22% of the training answers are refusals: 136 off-topic questions, 119 where the retriever
missed the source article, and 50 where the source article was removed on purpose. In many of these, related
articles from the same law were in context and the right answer was still to refuse. The model seems to have
over-learned "related but not exact → refuse". Next steps to try:
- a smaller refusal share,
- answerable examples where the answer sits in a less obvious article.

**Fusing the adapter into 4-bit weights loses part of the fine-tune.** `mlx_lm fuse` on the 4-bit base adds
the LoRA update to the weights and quantizes them back to 4 bits. The result is fast (84 tok/s, like the base
model), but verbatim quotes on the eval set fall from 94% to 67% and one out-of-scope question is answered
again. The LoRA update is small next to the 4-bit rounding step, so requantizing rounds much of it away.
Fusing into de-quantized weights and quantizing to 8 bits keeps the quality (same 4 over-refusals, every
metric within 2 points of the adapter), but runs at 50 tok/s. **The best setup measured here is the 4-bit
base with the adapter loaded at runtime:** 60 tok/s, ~4 GB peak memory and a 132 MB adapter file. Answers
take ~5–6 s locally vs ~4.5 s for Claude over the API; the LoRA model writes longer answers than the base
model on the eval set (204 vs 142 tokens on average).

**Checkpoint choice.** The final checkpoint (2 epochs) was chosen because it has the lowest validation loss,
not because of these tables. Validation loss was 1.738 → 0.675 → 0.625 → 0.620 → 0.611 at 0, 0.5, 1, 1.5 and
2 epochs. Every checkpoint is in the tables above.

## How it works

```
mevzuat-rag articles (6 laws)
   │
   ├─ gen_questions.py      Claude writes 2 questions per article (everyday + legal wording)
   │                        and 160 off-topic questions                          → 1,622 questions
   ├─ retrieve_contexts.py  mevzuat-rag's retriever (pgvector + bge-m3) picks 5 articles per question
   ├─ teacher.py            Claude answers with exactly the prompt the student will see;
   │                        answers are filtered mechanically          → 1,312 train / 71 valid / 122 test
   ├─ mlx_lm lora           QLoRA on Qwen3-4B-Instruct-2507 (4-bit)
   └─ evaluate.py           base vs LoRA vs Claude on two test sets; scripts/report.py builds the tables
```

### Data
- **Articles:** all of İş Kanunu, Tüketicinin Korunması Hakkında Kanun and KVKK, plus samples of TBK (180),
  TMK (180) and TTK (150). Articles shorter than 150 characters were skipped, leaving 731 articles.
- **Questions:** Claude Opus 5.5 wrote two questions per article, one in everyday language and one in legal
  terms. It also wrote 160 questions on topics none of these laws cover. Questions were generated with
  structured outputs through the Message Batches API.
- **Context:** each question gets the top-5 articles from mevzuat-rag's dense retriever. For 12% of training
  questions the source article was removed from the context on purpose. This teaches the model what a
  question looks like when the right answer is to refuse.
- **Teacher answers:** Claude answered every question with the same system prompt and context the student
  gets. An answer was kept only if it met one of these conditions:
  - every `[citation]` names an article in the context and every "quote" occurs verbatim in it, or
  - it is exactly the refusal sentence.

  1,505 of 1,622 answers passed. 108 were dropped for a non-verbatim quote, 8 for a citation outside the
  context, and 1 for having no citation. A wrong example would be learned as faithfully as a right one.

### Leakage controls
- **Test set:** split **by article**. No test question is about an article that appears in training.
- **Eval set:** mevzuat-rag's 35 hand-verified questions (31 answerable, 4 out of scope), run with production
  retrieval (query rewrite + dense search).
  - Its gold articles were excluded from question generation.
  - The off-topic training questions avoid its out-of-scope topics: traffic, tax, driving licence and
    military service.

### Training
| | |
|---|---|
| Base model | `mlx-community/Qwen3-4B-Instruct-2507-4bit` (4.0B parameters, 4-bit) |
| Method | QLoRA with mlx-lm 0.32; loss on the answer only (`mask_prompt`) |
| LoRA | rank 16, alpha 32, dropout 0.05, all 36 layers, q/k/v/o + gate/up/down projections |
| Trainable | 33.0M parameters (0.82%) |
| Schedule | 2 epochs, batch 2 × 4 gradient accumulation, lr 1e-4 cosine (20 warmup steps) |
| Sequence | up to 5,120 tokens (median example 1,756), gradient checkpointing |
| Hardware / time | Apple M4 Pro 24 GB, ~8 hours |

Config: [`lora_config.yaml`](lora_config.yaml).

### Cost
About **$20** of Claude API usage in total:
- Question generation: $2.77 (batch price)
- Teacher answers: $16.46 (batch price)
- Pilot: $0.31
- Claude eval run: $0.76

Training and local evaluation cost nothing extra.

## Limitations
- The metrics are mechanical. They show whether answers are **grounded**, meaning they cite and quote what
  they were given. They don't show whether answers are **legally correct**; that needs an LLM judge or a
  lawyer.
- The test set's questions, contexts and reference answers all come from Claude. The 35-question eval set is
  the only human-checked one, and it is small: each question is ~3 percentage points.
- The model is the student of a single teacher. Claude's mistakes in phrasing or interpretation are part of
  what it learned.
- Not legal advice.

## Run it

You need:
- Apple Silicon and [uv](https://docs.astral.sh/uv/)
- a local [mevzuat-rag](https://github.com/zekiyasin/mevzuat-rag) checkout next to this repo, with its
  database running (for retrieval)
- `ANTHROPIC_API_KEY` in `.env` for the steps that call Claude

```bash
uv sync
uv run python -m mevzuat_lora.gen_questions                                          # Claude, batch
uv run --project ../mevzuat-rag python scripts/retrieve_contexts.py "$PWD/data/questions.jsonl"
uv run --project ../mevzuat-rag python scripts/retrieve_contexts.py                  # eval contexts
uv run python -m mevzuat_lora.teacher data/contexts.jsonl                            # Claude, batch
uv run python -m mlx_lm lora -c lora_config.yaml                                     # ~8 h on M4 Pro
uv run python -m mevzuat_lora.evaluate --system lora --sets eval,test
uv run python scripts/report.py
```

The generated data (`data/`) and every model answer (`results/`) are committed. You can rebuild the tables
with `scripts/report.py` without running anything else.
