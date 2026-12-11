import os
from dotenv import load_dotenv
from groq import Groq
from itertools import cycle
import threading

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


# 🔥 LLM CALL WRAPPER
def call_llama(system_prompt, user_prompt, model="openai/gpt-oss-20b"):
    # Get next API key
    api_key = next(key_cycle)

    # Create client with that key
    client = Groq(api_key=api_key)

    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2,
        top_p=1
    )
    _record_usage(model, completion)

    return completion.choices[0].message.content.strip()

def call_llama_no_system(user_prompt, model="openai/gpt-oss-20b"):
    # Get next API key
    api_key = next(key_cycle)

    # Create client with that key
    client = Groq(api_key=api_key)

    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2,
        top_p=1
    )
    _record_usage(model, completion)

    return completion.choices[0].message.content.strip()

# TODO: qwen/qwen3.6-27b is a preview model and may be deprecated on short notice. Re-check before final paper submission.
def call_llama_vision(system_prompt, user_prompt, image_paths=None, model="qwen/qwen3.8-27b", max_tokens=800):
    import base64
    api_key = next(key_cycle)
    client = Groq(api_key=api_key)
    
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
                
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content_list}
        ],
        temperature=0.2,
        top_p=1,
        max_tokens=max_tokens,
        reasoning_effort="none"
    )
    _record_usage(model, completion)

    print(f"Token Usage (vision): {completion.usage}")

    return completion.choices[0].message.content.strip()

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
                # do NOT add to valid_keys → effectively deleted
            else:
                print(f"⚠️ Other error (kept key): {e}\n")
                valid_keys.append(key)

    # Update your key list
    api_keys = valid_keys

    print(f"\nRemaining valid keys: {len(api_keys)}")

    # Optional: print updated env string
    # print("Updated GROQ_API_KEYS:")
    # print(",".join(api_keys))