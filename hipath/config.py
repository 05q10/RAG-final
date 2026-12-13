from langchain_core.runnables import RunnableConfig

DEFAULTS = {
    "top_k": 3,
    "max_attempts": 5,
    "router_model": "llama-3.1-8b-instant",
    "verifier_model": "gemma4:31b",   # placeholder, fix to your valid vision model later
    "use_verifier": True,
    "use_backtracking": True,
}

def cfg(config: RunnableConfig) -> dict:
    """Merge defaults with any overrides passed via config['configurable']."""
    return {**DEFAULTS, **(config or {}).get("configurable", {})}