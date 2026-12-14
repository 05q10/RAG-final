import os
import threading
import time
from itertools import cycle

from dotenv import load_dotenv
from groq import Groq, RateLimitError
from langsmith import traceable, get_current_run_tree

load_dotenv()

_usage_lock = threading.Lock()
_usage_events = []


def reset_usage_log():
    with _usage_lock:
        _usage_events.clear()


def get_usage_events():
    with _usage_lock:
        return list(_usage_events)


def get_usage_summary():
    with _usage_lock:
        by_model = {}
        for ev in _usage_events:
            m = ev["model"]
            if m not in by_model:
                by_model[m] = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            by_model[m]["calls"] += 1
            by_model[m]["prompt_tokens"] += ev["prompt_tokens"]
            by_model[m]["completion_tokens"] += ev["completion_tokens"]
            by_model[m]["total_tokens"] += ev["total_tokens"]
        return by_model


def _record_usage(model, completion):
    u = getattr(completion, "usage", None)
    if u is None:
        return
    with _usage_lock:
        _usage_events.append({
            "model": model,
            "prompt_tokens": int(getattr(u, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(u, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(u, "total_tokens", 0) or 0),
        })


# Load and split keys
raw_keys = os.getenv("GROQ_API_KEYS", "")
api_keys = [k.strip() for k in raw_keys.split(",") if k.strip()]

if not api_keys:
    raise ValueError("No GROQ_API_KEYS found in .env")

# Create a cycling iterator
key_cycle = cycle(api_keys)


# ---------------------------------------------------------------------------
# Traced core call: every Groq request goes through here so LangSmith records
# latency, model name and token counts. On a 429 it moves on to the next key
# (a daily limit on one organization should not fail the whole call).
# ---------------------------------------------------------------------------
def _strip_images(inputs):
    """Keep base64 page images out of traces; log a placeholder instead."""
    clean = []
    for m in inputs.get("messages", []):
        c = m["content"]
        if isinstance(c, list):
            c = [p if p.get("type") == "text" else {"type": "image", "note": "omitted"} for p in c]
        clean.append({"role": m["role"], "content": c})
    return {"model": inputs.get("model"), "messages": clean}


@traceable(run_type="llm", name="groq_chat", process_inputs=_strip_images)
def _chat(model, messages, **kwargs):
    run = get_current_run_tree()
    if run is not None:
        run.metadata.update({"ls_provider": "groq", "ls_model_name": model})

    last_err = None
    retries = 0
    completion = None
    for _ in range(len(api_keys) + 1):
        try:
            client = Groq(api_key=next(key_cycle))
            completion = client.chat.completions.create(model=model, messages=messages, **kwargs)
            break
        except RateLimitError as e:
            last_err = e
            retries += 1
            msg = str(e)
            print(f"429 from Groq (retry {retries}, next key): {msg[:120]}")
            if "per day" not in msg and "(TPD)" not in msg:
                time.sleep(5)          # per-minute limit: brief pause before the next key
    if completion is None:
        raise last_err

    if run is not None:
        run.metadata.update({"n_key_retries": retries})
    _record_usage(model, completion)

    u = completion.usage
    return {
        "content": completion.choices[0].message.content.strip(),
        "usage_metadata": {
            "input_tokens": int(getattr(u, "prompt_tokens", 0) or 0),
            "output_tokens": int(getattr(u, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(u, "total_tokens", 0) or 0),
        },
    }


# 🔥 LLM CALL WRAPPERS
def call_llama(system_prompt, user_prompt, model="openai/gpt-oss-20b"):
    return _chat(
        model,
        [{"role": "system", "content": system_prompt},
         {"role": "user", "content": user_prompt}],
        temperature=0, top_p=1,
    )["content"]


def call_llama_no_system(user_prompt, model="openai/gpt-oss-20b"):
    return _chat(
        model,
        [{"role": "user", "content": user_prompt}],
        temperature=0, top_p=1,
    )["content"]


# TODO: qwen/qwen3.6-27b is a preview model and may be deprecated on short notice. Re-check before final paper submission.
def call_llama_vision(system_prompt, user_prompt, image_paths=None, model="qwen/qwen3.8-27b", max_tokens=800):
    import base64

    content_list = [{"type": "text", "text": user_prompt}]

    if image_paths:
        for path in image_paths:
            if os.path.exists(path):
                with open(path, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("utf-8")
                # assume jpeg or png based on extension, fallback to jpeg
                ext = path.split('.')[-1].lower()
                mime = "image/png" if ext == "png" else "image/jpeg"
                content_list.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}"}
                })

    out = _chat(
        model,
        [{"role": "system", "content": system_prompt},
         {"role": "user", "content": content_list}],
        temperature=0, top_p=1, max_tokens=max_tokens, reasoning_effort="none",
    )
    print(f"Token Usage (vision): {out['usage_metadata']}")
    return out["content"]


if __name__ == "__main__":
    test_system_prompt = "You are a concise assistant."
    test_user_prompt = "Say hello in 5 words."

    print(f"Found {len(api_keys)} API keys\n")

    valid_keys = []

    for i, key in enumerate(api_keys, start=1):
        masked = key[:4] + "..." + key[-4:]
        print(f"--- Testing key {i}/{len(api_keys)}: {masked} ---")

        try:
            client = Groq(api_key=key)

            completion = client.chat.completions.create(
                model="openai/gpt-oss-20b",
                messages=[
                    {"role": "system", "content": test_system_prompt},
                    {"role": "user", "content": test_user_prompt}
                ],
                temperature=0.2,
                top_p=1
            )

            response = completion.choices[0].message.content.strip()
            print(f"✅ Success: {response}\n")

            valid_keys.append(key)

        except Exception as e:
            error_msg = str(e).lower()

            if "invalid api key" in error_msg or "unauthorized" in error_msg:
                print(f"❌ Invalid key removed\n")
            else:
                print(f"⚠️ Other error (kept key): {e}\n")
                valid_keys.append(key)

    api_keys = valid_keys

    print(f"\nRemaining valid keys: {len(api_keys)}")