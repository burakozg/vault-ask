"""Index-side topic labels for notes no topic page reaches (README "Index").

Nothing is written to the vault. A note gets labels only when no `99 topics/`
page links it (by wikilink or clippings region); an LLM picks which existing
topic pages it is genuinely about, from the vault's own list, so labels can
never invent a page. Labels live in the `labels` table, outside `edges`, so the
delete-then-insert rhythm that recomputes edges on every re-chunk cannot erase
them. `labelled` remembers every note judged (even with zero labels) by content
hash, so a rerun only pays for new or edited notes.

Only `open` notes are sent to the model: embedding is the one call allowed to
touch `personal` notes, and that stays local.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sqlite3
from dataclasses import dataclass

import litellm

from .config import Settings

log = logging.getLogger("vault_ask.label")

_MAX_CHARS = 2500
_TIMEOUT_S = 40
_MAX_LABELS = 4

_PROMPT = """\
You label a saved note with the topic pages it is genuinely about.

Rules:
- Pick 0-4 names from the list below, copied exactly. Fewer is better.
- "About" means the note is mainly concerned with that thing, not that it is
  mentioned in passing. A generic topic ("AI") only when nothing more specific
  fits.
- Never invent a name that is not in the list. If nothing fits, return [].

Topic pages:
{topics}

Reply with ONLY a JSON array of strings.

Note title: {title}
Note text:
{text}
"""


@dataclass
class LabelReport:
    candidates: int = 0
    labelled: int = 0
    labels: int = 0
    failed: int = 0

    def summary(self) -> str:
        return (
            f"  notes judged: {self.candidates}\n  with >=1 label: {self.labelled}\n"
            f"  labels written: {self.labels}\n  failed: {self.failed}"
        )


def topic_pages(conn: sqlite3.Connection) -> dict[str, str]:
    """Normalised-title-agnostic map of exact title -> doc_id for `99 topics/`."""
    return {
        r["title"]: r["doc_id"]
        for r in conn.execute(
            "SELECT doc_id, title FROM docs WHERE doc_id LIKE '99 topics/%' "
            "AND title IS NOT NULL ORDER BY title"
        )
    }


def unreached_docs(conn: sqlite3.Connection, *, redo: bool = False) -> list[sqlite3.Row]:
    """Open notes outside `99 topics/` that no topic page already reaches and
    that have not been judged at their current content."""
    return conn.execute(
        """
        SELECT d.doc_id, d.title, d.content_hash FROM docs d
        WHERE d.sensitivity = 'open' AND d.doc_id NOT LIKE '99 topics/%'
          AND d.doc_id NOT IN (SELECT dst FROM edges WHERE kind = 'topic' AND resolved = 1)
          AND d.doc_id NOT IN (SELECT src FROM edges WHERE kind = 'wikilink'
                               AND resolved = 1 AND dst LIKE '99 topics/%')
          AND (:redo OR NOT EXISTS (SELECT 1 FROM labelled l
                                    WHERE l.doc_id = d.doc_id
                                      AND l.content_hash = d.content_hash))
        ORDER BY d.doc_id
        """,
        {"redo": int(redo)},
    ).fetchall()


def parse_labels(text: str, known: dict[str, str]) -> list[str] | None:
    """Doc ids for the names the model returned; names not in ``known`` are
    dropped. None if the reply is not a JSON array at all."""
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return None
    try:
        names = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(names, list):
        return None
    lowered = {t.lower(): d for t, d in known.items()}
    out: list[str] = []
    for name in names:
        doc = lowered.get(str(name).strip().lower())
        if doc and doc not in out:
            out.append(doc)
    return out[:_MAX_LABELS]


async def _label_one(cfg: Settings, topics_block: str, title: str, text: str) -> str:
    response = await litellm.acompletion(
        model=cfg.models.rerank,
        messages=[
            {
                "role": "user",
                "content": _PROMPT.format(topics=topics_block, title=title, text=text),
            }
        ],
        api_key=cfg.openrouter_api_key.get_secret_value() if cfg.openrouter_api_key else None,
        temperature=0,
        timeout=_TIMEOUT_S,
    )
    return response.choices[0].message.content or ""


def _note_text(conn: sqlite3.Connection, doc_id: str) -> str:
    rows = conn.execute(
        "SELECT body FROM chunks WHERE doc_id = ? ORDER BY ordinal", (doc_id,)
    ).fetchall()
    return "\n".join(r["body"] or "" for r in rows)[:_MAX_CHARS]


async def label_notes(
    conn: sqlite3.Connection,
    cfg: Settings,
    *,
    limit: int | None = None,
    redo: bool = False,
    concurrency: int = 6,
    dry_run: bool = False,
) -> LabelReport:
    known = topic_pages(conn)
    report = LabelReport()
    todo = unreached_docs(conn, redo=redo)
    if limit is not None:
        todo = todo[:limit]
    report.candidates = len(todo)
    if dry_run or not todo or not known:
        return report

    topics_block = "\n".join(f"- {t}" for t in known)
    sem = asyncio.Semaphore(concurrency)

    async def work(row: sqlite3.Row):
        async with sem:
            text = _note_text(conn, row["doc_id"])
            try:
                reply = await _label_one(cfg, topics_block, row["title"] or row["doc_id"], text)
            except Exception:
                log.warning("label.call_failed doc=%s", row["doc_id"], exc_info=True)
                return row, None
            return row, parse_labels(reply, known)

    for row, docs in await asyncio.gather(*(work(r) for r in todo)):
        if docs is None:
            report.failed += 1
            continue
        conn.execute("DELETE FROM labels WHERE doc_id = ?", (row["doc_id"],))
        conn.executemany(
            "INSERT OR IGNORE INTO labels (doc_id, topic_doc) VALUES (?, ?)",
            [(row["doc_id"], d) for d in docs],
        )
        conn.execute(
            "INSERT OR REPLACE INTO labelled (doc_id, content_hash) VALUES (?, ?)",
            (row["doc_id"], row["content_hash"]),
        )
        report.labels += len(docs)
        report.labelled += 1 if docs else 0
    conn.commit()
    return report
