from vault_ask.label import parse_labels

KNOWN = {"Anthropic": "99 topics/anthropic.md", "AI agents": "99 topics/ai-agents.md"}


def test_maps_names_to_pages_case_insensitively() -> None:
    assert parse_labels('["anthropic", "AI agents"]', KNOWN) == [
        "99 topics/anthropic.md",
        "99 topics/ai-agents.md",
    ]


def test_drops_names_that_are_not_pages() -> None:
    assert parse_labels('["Anthropic", "Invented Corp"]', KNOWN) == ["99 topics/anthropic.md"]


def test_empty_array_is_a_valid_answer() -> None:
    assert parse_labels("[]", KNOWN) == []


def test_not_json_is_none() -> None:
    assert parse_labels("I think Anthropic", KNOWN) is None
