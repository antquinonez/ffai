# Copyright (c) 2025 Antonio Quinonez / Far Finer LLC
# SPDX-License-Identifier: MIT
# Contact: antquinonez@farfiner.com

"""Dependency-name extraction from prompt templates.

A prompt that interpolates ``{{name.response}}`` depends on the prompt
named ``name``.  This module extracts those names so the execution-graph
builder can derive dependency edges directly from template text
(see ``ffai.core.graph.build_execution_graph_with_edges``).
"""

from __future__ import annotations

from .prompt_utils import INTERPOLATION_PATTERN


def extract_template_references(text: str) -> list[str]:
    """Extract prompt names referenced via ``{{name.response}}`` patterns.

    Matches the exact pattern that ``interpolate_prompt`` consumes
    (``ffai.core.prompt_utils.INTERPOLATION_PATTERN``), including
    field-path variants such as ``{{name.response.items.0}}``.

    Args:
        text: Template text, typically a graph prompt.

    Returns:
        Referenced prompt names in first-appearance order, without
        duplicates.  Empty list when the text contains no references.

    """
    if not text:
        return []

    names = [match[0] for match in INTERPOLATION_PATTERN.findall(text)]
    return list(dict.fromkeys(names))
