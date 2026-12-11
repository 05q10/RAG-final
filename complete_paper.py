import os
import sys
import json
import inspect

def run_tree_pipeline(input_folder: str, cache_key: dict = None, quota_budget: int = None):
    """
    Runs complete pipeline:
    Phase 1 -> Process pages
    Phase 2 -> Build tree + HTML + JSON

    Args:
        input_folder (str): Path to raw input folder (e.g., evaluation/1707.07048)
    """

    # 🔧 Ensure project root is in path
    PROJECT_ROOT = os.path.abspath(".")
    if PROJECT_ROOT not in sys.path:
        sys.path.append(PROJECT_ROOT)

    from phases.phase1.helpers import process_pages, PHASE1_PROMPT_VERSION
    from phases.phase2.helpers import process_tree
    from models.groq import call_llama, call_llama_vision

    # 📁 Extract folder name (doc_id)
    folder_name = os.path.basename(os.path.normpath(input_folder))

    if not folder_name:
        raise ValueError("Invalid input folder")

    # 📁 Output folder = output/<same_name>
    output_folder = os.path.join("output", folder_name)
    os.makedirs(output_folder, exist_ok=True)

    # 🚀 Phase 1
    print(f"\n🚀 Phase 1: Processing pages from '{input_folder}'...")
    process_pages(input_folder, output_folder, cache_key=cache_key, quota_budget=quota_budget)
    print(f"✅ Phase 1 Complete! Output → '{output_folder}'")

    # 🌳 Phase 2
    print(f"\n🌳 Phase 2: Building tree from '{output_folder}'...")
    process_tree(output_folder)
    print(f"✅ Phase 2 Complete!")

    meta_path = f"trees/{folder_name}.meta.json"
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump({
            "cache_key": cache_key,
            "vision_model": inspect.signature(call_llama_vision).parameters["model"].default,
            "text_model": inspect.signature(call_llama).parameters["model"].default,
            "prompt_version": PHASE1_PROMPT_VERSION,
        }, mf, indent=2)

    print("\n📦 Outputs:")
    print(f"- HTML → tree_views/{folder_name}.html")
    print(f"- JSON → trees/{folder_name}.json")

    return {
        "input": input_folder,
        "output": output_folder,
        "html": f"tree_views/{folder_name}.html",
        "json": f"trees/{folder_name}.json"
    }