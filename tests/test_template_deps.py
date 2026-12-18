# Copyright (c) 2025 Antonio Quinonez / Far Finer LLC
# SPDX-License-Identifier: MIT

from __future__ import annotations

from ffai.core.template_deps import extract_template_references


class TestExtractTemplateReferences:
    def test_single_reference(self):
        assert extract_template_references("Summarize: {{topic.response}}") == ["topic"]

    def test_field_path_reference(self):
        assert extract_template_references("{{data.response.items.0.name}}") == ["data"]

    def test_multiple_references_preserve_order(self):
        assert (
            extract_template_references("{{b.response}} then {{a.response}}") == ["b", "a"]
        )

    def test_repeated_references_deduplicated(self):
        assert (
            extract_template_references("{{a.response}} {{b.response}} {{a.response}}")
            == ["a", "b"]
        )

    def test_mixed_with_field_paths(self):
        text = "Compare {{a.response}} and {{a.response.x.y}} vs {{b.response}}"
        assert extract_template_references(text) == ["a", "b"]

    def test_single_brace_variable_ignored(self):
        assert extract_template_references("Use {topic} here") == []

    def test_status_reference_ignored(self):
        assert extract_template_references("Check {{a.status}}") == []

    def test_no_references(self):
        assert extract_template_references("Plain prompt text") == []

    def test_empty_string(self):
        assert extract_template_references("") == []
