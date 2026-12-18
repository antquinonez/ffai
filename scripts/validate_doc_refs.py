#!/usr/bin/env python3
"""Validate that documentation code references resolve against the live API.

Extracts every ``ffai.<attr>`` and ``ffai.<namespace>.<attr>`` call from the
Sphinx sources and the README, then checks each receiver against a real FFAI
instance (WorkflowEngine, HistoryManager) and the RAG class. Exits non-zero
if any reference is broken, so it can gate CI.

Run from anywhere: paths are anchored to the repo root.

Usage:
    .venv/bin/python scripts/validate_doc_refs.py
"""
import re
import sys
from pathlib import Path

from ffai.core.client_base import FFAIClientBase
from ffai.FFAI import FFAI

ROOT = Path(__file__).resolve().parent.parent

TWO_LEVEL = re.compile(r"\bffai\.([a-zA-Z_][a-zA-Z_0-9]*)\.([a-zA-Z_][a-zA-Z_0-9]*)\s*\(")
ONE_LEVEL = re.compile(r"\bffai\.([a-zA-Z_][a-zA-Z_0-9]*)\s*\(")


class _StubClient(FFAIClientBase):
    model = "stub"
    system_instructions = ""

    def generate_response(self, prompt, **kwargs):
        return "ok"

    def clear_conversation(self):
        pass

    def get_conversation_history(self):
        return []

    def set_conversation_history(self, history):
        pass

    def clone(self):
        return self


def _load_rag_class():
    try:
        from ffai.rag.rag import RAG

        return RAG
    except Exception as e:
        print(f"NOTE: RAG import unavailable, ffai.rag.* refs cannot be checked: {e}")
        return None


def main() -> int:
    ffai = FFAI(_StubClient())
    rag_class = _load_rag_class()
    facade_attrs = set(dir(ffai))

    files = sorted((ROOT / "docs" / "sphinx" / "source").rglob("*.rst"))
    files.append(ROOT / "README.md")

    ok_count = 0
    broken = []

    for path in files:
        rel = path.relative_to(ROOT)
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for match in TWO_LEVEL.finditer(line):
                namespace, method = match.group(1), match.group(2)
                if namespace == "rag":
                    exists = rag_class is not None and hasattr(rag_class, method)
                    target = "RAG"
                elif namespace in facade_attrs:
                    obj = getattr(ffai, namespace)
                    if obj is None:
                        exists = False
                        target = "None"
                    else:
                        exists = hasattr(obj, method)
                        target = type(obj).__name__
                else:
                    exists = False
                    target = "MISSING_NAMESPACE"
                if exists:
                    ok_count += 1
                else:
                    broken.append(f"{rel}:{line_no}  ffai.{namespace}.{method}()  ({target})")

            for match in ONE_LEVEL.finditer(line):
                if TWO_LEVEL.match(line, match.start()):
                    continue
                attr = match.group(1)
                if hasattr(ffai, attr):
                    ok_count += 1
                else:
                    broken.append(f"{rel}:{line_no}  ffai.{attr}()  (FFAI)")

    print(f"Doc files scanned:     {len(files)}")
    print(f"OK references:         {ok_count}")
    print(f"BROKEN references:     {len(broken)}")
    for entry in broken:
        print(f"  {entry}")

    if broken:
        print("\nFAIL: broken ffai.* references in documentation")
        return 1
    print("\nPASS: all ffai.* references resolve")
    return 0


if __name__ == "__main__":
    sys.exit(main())
