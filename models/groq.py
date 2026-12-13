
import os
import base64
import mimetypes
import threading
from itertools import cycle

from dotenv import load_dotenv
from groq import Groq
from langsmith import traceable, get_current_run_tree

load_dotenv()

_usage_lock = threading.Lock()
_usage_events = []


# ---------------------------------------------------------------------------
# TOKEN USAGE TRACKING
# ---------------------------------------------------------------------------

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
                by_model[m] = {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0
                }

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
            "prompt_tokens": int(
                getattr(u, "prompt_tokens", 0) or 0
            ),
            "completion_tokens": int(
                getattr(u, "completion_tokens", 0) or 0
            ),
            "total_tokens": int(
                getattr(u, "total_tokens", 0) or 0
            ),
        })


# ---------------------------------------------------------------------------
# GROQ API KEY ROTATION
# ---------------------------------------------------------------------------

raw_keys = os.getenv("GROQ_API_KEYS", "")

api_keys = [
    k.strip()
    for k in raw_keys.split(",")
    if k.strip()
]

if not api_keys:
    raise ValueError("No GROQ_API_KEYS found in .env")

key_cycle = cycle(api_keys)


# ---------------------------------------------------------------------------
# LANGSMITH TRACE INPUT PROCESSOR
# ---------------------------------------------------------------------------

def _strip_images(inputs):
    """Keep base64 page images out of LangSmith traces."""

    clean = []

    for m in inputs.get("messages", []):
        c = m["content"]

        if isinstance(c, list):
            c = [
                p if p.get("type") == "text"
                else {"type": "image", "note": "omitted"}
                for p in c
            ]

        clean.append({
            "role": m["role"],
            "content": c
        })

    return {
        "model": inputs.get("model"),
        "messages": clean
    }


# ---------------------------------------------------------------------------
# CORE GROQ CHAT FUNCTION
# ---------------------------------------------------------------------------

@traceable(
    run_type="llm",
    name="groq_chat",
    process_inputs=_strip_images
)
def _chat(model, messages, **kwargs):

    client = Groq(api_key=next(key_cycle))

    completion = client.chat.completions.create(
        model=model,
        messages=messages,
        **kwargs
    )

    _record_usage(model, completion)

    run = get_current_run_tree()

    if run is not None:
        run.metadata.update({
            "ls_provider": "groq",
            "ls_model_name": model
        })

    usage = completion.usage

    return {
        "content": completion.choices[0].message.content.strip(),

        "usage_metadata": {
            "input_tokens": int(
                getattr(usage, "prompt_tokens", 0) or 0
            ),
            "output_tokens": int(
                getattr(usage, "completion_tokens", 0) or 0
            ),
            "total_tokens": int(
                getattr(usage, "total_tokens", 0) or 0
            ),
        }
    }


# ---------------------------------------------------------------------------
# STANDARD LLM CALL
# ---------------------------------------------------------------------------

def call_llama(
    system_prompt,
    user_prompt,
    model="openai/gpt-oss-20b"
):

    return _chat(
        model,
        [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=0,
        top_p=1
    )["content"]


# ---------------------------------------------------------------------------
# LLM CALL WITHOUT SYSTEM PROMPT
# ---------------------------------------------------------------------------

def call_llama_no_system(
    user_prompt,
    model="openai/gpt-oss-20b"
):

    return _chat(
        model,
        [
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=0,
        top_p=1
    )["content"]


# ---------------------------------------------------------------------------
# VISION LLM CALL
# Supports multiple image paths
# ---------------------------------------------------------------------------

def call_llama_vision(
    system_prompt,
    user_prompt,
    image_paths=None,
    model="qwen/qwen3.8-27b",
    max_tokens=800
):

    content_list = [
        {
            "type": "text",
            "text": user_prompt
        }
    ]

    # Attach images if provided
    if image_paths:

        for path in image_paths:

            if not os.path.isfile(path):
                raise FileNotFoundError(
                    f"Image not found: {path}"
                )

            mime_type, _ = mimetypes.guess_type(path)
            mime_type = mime_type or "image/jpeg"

            with open(path, "rb") as image_file:

                encoded_image = base64.b64encode(
                    image_file.read()
                ).decode("utf-8")

            content_list.append({
                "type": "image_url",
                "image_url": {
                    "url": (
                        f"data:{mime_type};base64,"
                        f"{encoded_image}"
                    )
                }
            })

    messages = []

    if system_prompt:
        messages.append({
            "role": "system",
            "content": system_prompt
        })

    messages.append({
        "role": "user",
        "content": content_list
    })

    return _chat(
        model,
        messages,
        temperature=0,
        top_p=1,
        max_tokens=max_tokens
    )["content"]
