from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import litellm
import pytest

from vault_ask.ask import retrieve
from vault_ask.chunk import replace_chunks
from vault_ask.config import ChunkingConfig, Settings
from vault_ask.db import connect
from vault_ask.rerank import apply_grades, parse_grades, rerank
from vault_ask.retrieval import SearchHit

CHUNKING = ChunkingConfig(target_tokens=1000, hard_split_tokens=2000)


def _hit(chunk_id: str) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        doc_id=chunk_id,
        path=f"{chunk_id}.md",
        title=chunk_id,
        heading_path="",
        prelude="",
        body=f"body of {chunk_id}",
        sensitivity="open",
        score=1.0,
    )


class _Fake:
    def __init__(
        self, text: str | None = None, *, raises: bool = False, rate_limited: int = 0
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self._text = text
        self._raises = raises
        self._rate_limited = rate_limited

    async def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if len(self.calls) <= self._rate_limited:
            raise litellm.RateLimitError("429", llm_provider="openrouter", model="m")
        if self._raises:
            raise RuntimeError("boom")
        message = SimpleNamespace(content=self._text)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class TestParseGrades:
    def test_labelled_lines(self) -> None:
        assert parse_grades("1: 3\n2: 0\n3: 2", 3) == [3, 0, 2]

    def test_grade_word_before_the_number(self) -> None:
        # Seen live from the rerank model: `3: grade 3`.
        assert parse_grades("3: grade 3\n1: Grade 2", 3) == [2, 0, 3]

    def test_labelled_lines_out_of_order(self) -> None:
        assert parse_grades("3: 2\n1: 3\n2: 0", 3) == [3, 0, 2]

    def test_labelled_in_a_code_fence_with_chatter(self) -> None:
        assert parse_grades("Here you go:\n```\n1: 1\n2: 2\n```", 2) == [1, 2]

    def test_unlisted_candidates_are_grade_zero(self) -> None:
        # What flash-lite actually returned live: only the relevant ones.
        assert parse_grades("8: 3\n10: 3\n28: 3", 30) == [
            3 if i in (8, 10, 28) else 0 for i in range(1, 31)
        ]

    def test_none_means_nothing_is_relevant(self) -> None:
        assert parse_grades("none", 3) == [0, 0, 0]
        assert parse_grades("`None`", 3) == [0, 0, 0]

    @pytest.mark.parametrize(
        "text",
        [
            "1: 3\n4: 2",  # candidate 4 does not exist
            "0: 3",  # candidates are numbered from 1
            "1: 3\n2: 9\n3: 1",  # grade out of range
            "1: 3\n1: 2",  # candidate 1 graded two ways
            "1: 3\n2: 1.5",  # fractional grade
        ],
    )
    def test_rejects_labelled_replies_that_are_malformed(self, text: str) -> None:
        assert parse_grades(text, 3) is None

    def test_bare_list_fallback(self) -> None:
        assert parse_grades("[3, 0, 2]", 3) == [3, 0, 2]

    def test_bare_comma_separated_floats(self) -> None:
        # What gemini-2.5-flash-lite returned in production to the old prompt.
        assert parse_grades("1.0, 0.0, 3.0", 3) == [1, 0, 3]

    @pytest.mark.parametrize(
        "text", ["[1, 2]", "[1, 2, 9]", "[1, 2, 3.5]", '["a","b","c"]', "[-1, 1, 2]", "nope", ""]
    )
    def test_rejects_bare_lists_that_are_not_n_whole_grades(self, text: str) -> None:
        assert parse_grades(text, 3) is None


class TestApplyGrades:
    def test_orders_by_grade_then_original_order_and_drops_zeros(self) -> None:
        hits = [_hit("a"), _hit("b"), _hit("c"), _hit("d")]
        out = apply_grades(hits, [1, 0, 3, 1])
        assert [h.chunk_id for h in out] == ["c", "a", "d"]

    def test_all_zero_is_ignored_not_obeyed(self) -> None:
        hits = [_hit("a"), _hit("b")]
        assert apply_grades(hits, [0, 0]) == hits


class TestRerank:
    async def test_sparse_reply_keeps_only_the_listed_candidates(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "acompletion", _Fake("3: 2\n1: 3"))
        out = await rerank(Settings(), "q", [_hit("a"), _hit("b"), _hit("c")])
        assert out is not None and [h.chunk_id for h in out] == ["a", "c"]

    async def test_returns_pruned_reordered_hits(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = _Fake("1: 0\n2: 3\n3: 2")
        monkeypatch.setattr(litellm, "acompletion", fake)
        out = await rerank(Settings(), "q", [_hit("a"), _hit("b"), _hit("c")])
        assert out is not None
        assert [h.chunk_id for h in out] == ["b", "c"]
        assert fake.calls[0]["model"] == Settings().models.rerank

    async def test_model_failure_returns_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(litellm, "acompletion", _Fake(raises=True))
        assert await rerank(Settings(), "q", [_hit("a"), _hit("b")]) is None

    async def test_unparseable_reply_returns_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(litellm, "acompletion", _Fake("I think the first one."))
        assert await rerank(Settings(), "q", [_hit("a"), _hit("b")]) is None

    async def test_one_rate_limit_is_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("vault_ask.rerank._RETRY_DELAY_S", 0.0)
        fake = _Fake("1: 0\n2: 3", rate_limited=1)
        monkeypatch.setattr(litellm, "acompletion", fake)
        out = await rerank(Settings(), "q", [_hit("a"), _hit("b")])
        assert out is not None and [h.chunk_id for h in out] == ["b"]
        assert len(fake.calls) == 2

    async def test_persistent_rate_limit_gives_up_after_one_retry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("vault_ask.rerank._RETRY_DELAY_S", 0.0)
        fake = _Fake("1: 3\n2: 3", rate_limited=5)
        monkeypatch.setattr(litellm, "acompletion", fake)
        assert await rerank(Settings(), "q", [_hit("a"), _hit("b")]) is None
        assert len(fake.calls) == 2

    async def test_other_errors_are_not_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = _Fake(raises=True)
        monkeypatch.setattr(litellm, "acompletion", fake)
        assert await rerank(Settings(), "q", [_hit("a"), _hit("b")]) is None
        assert len(fake.calls) == 1

    async def test_single_candidate_makes_no_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = _Fake("1: 3")
        monkeypatch.setattr(litellm, "acompletion", fake)
        assert await rerank(Settings(), "q", [_hit("a")]) is None
        assert fake.calls == []


@pytest.fixture
def db(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    conn = connect(tmp_path / "index.sqlite")
    for doc_id, sensitivity in (("d1", "open"), ("d2", "open"), ("d3", "personal")):
        conn.execute(
            "INSERT INTO docs (doc_id, path, title, rev, content_hash, sensitivity) "
            "VALUES (?, ?, ?, 'r', 'h', ?)",
            (doc_id, f"{doc_id}.md", doc_id, sensitivity),
        )
        replace_chunks(
            conn,
            doc_id=doc_id,
            path=f"{doc_id}.md",
            title=doc_id,
            sensitivity=sensitivity,
            markdown="## H\n\nwidget notes",
            cfg=CHUNKING,
        )
    conn.commit()
    yield conn
    conn.close()


class TestRetrieveWithRerank:
    async def test_irrelevant_candidates_are_dropped(
        self, db: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("VAULTASK_RETRIEVAL__RERANK_ENABLED", "true")
        fake = _Fake("1: 0\n2: 3\n3: 3")
        monkeypatch.setattr(litellm, "acompletion", fake)
        hits = await retrieve(db, Settings(), "widget", allow_web=False)
        assert len(fake.calls) == 1
        assert len(hits) == 2

    async def test_rerank_failure_falls_back_to_fused_order(
        self, db: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("VAULTASK_RETRIEVAL__RERANK_ENABLED", "true")
        monkeypatch.setattr(litellm, "acompletion", _Fake(raises=True))
        hits = await retrieve(db, Settings(), "widget", allow_web=False)
        assert len(hits) == 3

    async def test_disabled_makes_no_call(
        self, db: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = _Fake("1: 3\n2: 3\n3: 3")
        monkeypatch.setattr(litellm, "acompletion", fake)
        await retrieve(db, Settings(), "widget", allow_web=False)
        assert fake.calls == []

    async def test_web_mode_never_sends_personal_chunks_to_the_reranker(
        self, db: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("VAULTASK_RETRIEVAL__RERANK_ENABLED", "true")
        fake = _Fake("1: 3\n2: 3")
        monkeypatch.setattr(litellm, "acompletion", fake)
        hits = await retrieve(db, Settings(), "widget", allow_web=True)
        assert {h.sensitivity for h in hits} == {"open"}
        assert "d3" not in fake.calls[0]["messages"][1]["content"]


class TestQuotaAfterGrading:
    def _h(self, cid: str, source: str, grade: int | None):
        from dataclasses import replace

        from vault_ask.retrieval import SearchHit

        return replace(
            SearchHit(cid, cid, cid, cid, "", "", "", "open", 1.0, source=source), grade=grade
        )

    def test_graph_chunks_need_grade_and_fit_the_quota(self) -> None:
        from vault_ask.ask import _quota_after_grading

        graded = [
            self._h("d1", "vector", 3),
            self._h("g1", "graph", 3),
            self._h("g2", "graph", 1),  # below min_grade
            self._h("g3", "graph", 2),
            self._h("g4", "graph", 3),  # quota of 2 already used
            self._h("d2", "fts", 2),
        ]
        out = _quota_after_grading(graded, final_k=10, slots=2, min_grade=2)
        assert [h.chunk_id for h in out] == ["d1", "g1", "g3", "d2"]
