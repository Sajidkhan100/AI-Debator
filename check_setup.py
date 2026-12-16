"""Run:  python check_setup.py        (add --live to send ONE tiny test request per provider)"""
import sys

from llm import ask_llm, configured_providers, describe_config, provider_for

info = describe_config()
print("Providers configured:", {k: ("yes" if v else "NO") for k, v in info["configured"].items()})
print("Default provider    :", info["default_provider"])
print("Groq model          :", info["groq_model"])
print("DeepSeek model      :", info["deepseek_model"] or "(not set)")
print("DeepSeek endpoint   :", "set" if info["deepseek_endpoint_set"] else "(not set)")
print("Per-agent routing   :", info["per_agent"])
print("Tavily search key   :", "yes" if info["search_keys"]["tavily"] else "no (optional)")

for name in ("ddgs", "trafilatura", "langgraph", "pypdf", "streamlit", "pydantic"):
    try:
        __import__(name)
        print(f"import {name:12}: ok")
    except ImportError:
        print(f"import {name:12}: MISSING -> pip install {name}")

if "--live" in sys.argv:
    import llm
    for provider, ok in configured_providers().items():
        if not ok:
            continue
        llm.set_provider_override(provider)
        try:
            print(f"[{provider}] live test:", ask_llm("Reply with the single word OK.", "ping", agent="clerk")[:40])
        except Exception as exc:  # noqa: BLE001
            print(f"[{provider}] live test FAILED: {type(exc).__name__}: {exc}")
