"""Claude client + a resumable Message Batches helper.

Data generation is not latency-sensitive, so it goes through the Batches API at
50% of the normal price. The batch id is saved to data/batches/<name>.json so a
crashed or interrupted script picks the same batch up again instead of paying twice.
"""

import json
import time
from functools import lru_cache

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request
from dotenv import load_dotenv

from mevzuat_lora.common import DATA

MODEL = "claude-opus-5-5"
PRICE_IN, PRICE_OUT = 4 / 1e6, 20 / 1e6  # $ per token, standard; batches are half


@lru_cache(maxsize=1)
def client() -> anthropic.Anthropic:
    load_dotenv()
    return anthropic.Anthropic()


def run_batch(name: str, requests: dict[str, dict]) -> dict[str, anthropic.types.Message]:
    """requests: custom_id -> Messages params. Returns custom_id -> Message (succeeded only)."""
    state_file = DATA / "batches" / f"{name}.json"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    if state_file.exists():
        batch_id = json.loads(state_file.read_text())["id"]
        print(f"resuming batch {batch_id}")
    else:
        batch = client().messages.batches.create(
            requests=[
                Request(custom_id=cid, params=MessageCreateParamsNonStreaming(**params))
                for cid, params in requests.items()
            ]
        )
        batch_id = batch.id
        state_file.write_text(json.dumps({"id": batch_id, "n": len(requests)}))
        print(f"created batch {batch_id} with {len(requests)} requests")

    while True:
        b = client().messages.batches.retrieve(batch_id)
        c = b.request_counts
        print(f"  {b.processing_status}: processing {c.processing}, ok {c.succeeded}, err {c.errored}", flush=True)
        if b.processing_status == "ended":
            break
        time.sleep(30)

    out, tokens_in, tokens_out = {}, 0, 0
    for r in client().messages.batches.results(batch_id):
        if r.result.type == "succeeded":
            msg = r.result.message
            if msg.stop_reason in ("end_turn", "stop_sequence"):
                out[r.custom_id] = msg
            tokens_in += msg.usage.input_tokens
            tokens_out += msg.usage.output_tokens
        else:
            print(f"  {r.custom_id}: {r.result.type}")
    cost = (tokens_in * PRICE_IN + tokens_out * PRICE_OUT) / 2
    print(f"{len(out)}/{len(requests)} ok · tokens in {tokens_in:,} out {tokens_out:,} · ≈ ${cost:.2f} (batch price)")
    return out


def text_of(msg) -> str:
    return "".join(b.text for b in msg.content if b.type == "text").strip()
