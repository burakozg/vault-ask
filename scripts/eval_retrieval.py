#!/usr/bin/env python
# ruff: noqa: E501, S311, B007, B905
"""Score retrieval variants against questions whose right answers are known.

    VAULTASK_INDEX__DB_PATH=snapshot.sqlite uv run python scripts/eval_retrieval.py
    ... eval_retrieval.py --variants off,current,wiki --seed 7

`measure_graph_expansion.py` only counts what expansion *changed*; it cannot say
whether the change was good. This scores answers against a gold set.

The gold sets are **derived from the vault's own structure, not hand-labelled**
(so they are as good as the vault's curation, and biased toward whatever the
writers linked):

* topic:   "What have I read about <topic note title>?" — gold is the notes the
           topic note's `clippings` region lists (kind `topic` edges).
* hub:     the same question for `99 topics/` notes that link notes by wikilink
           but have no clippings region — gold is what they link to. This is
           where wikilink expansion can help and topic-edge expansion cannot.
* control: a note's own title as the question; gold is that note. Expansion has
           nothing to add here, so this is the "did it get in the way" check.

Metrics, per set, at `final_top_k` (16): recall (gold found / min(|gold|, k)),
MRR of the first gold hit, and for control hit rate. Needs a reachable Ollama
(embeddings) and an OpenRouter key (rerank); rerank replies are cached within a
run, so variants that produce the same candidates cost one call.
"""

from __future__ import annotations

import argparse
import asyncio
import random
import re
import sqlite3
import sys

from vault_ask import ask as ask_mod
from vault_ask import rerank as rerank_mod
from vault_ask.config import Settings, load_settings
from vault_ask.db import connect

VARIANTS: dict[str, dict] = {
    "off": {"graph_enabled": False},
    "current": {},
    "cap2": {"max_chunks_per_doc": 2},
    "cap1": {"max_chunks_per_doc": 1},
    "rerankfirst": {"graph_rerank_first": True},
    "wiki": {"graph_wikilinks": True},
    "wiki+rf": {"graph_wikilinks": True, "graph_rerank_first": True},
    "wiki+rf+cap2": {
        "graph_wikilinks": True,
        "graph_rerank_first": True,
        "max_chunks_per_doc": 2,
    },
    "wiki+rf+cap2+slots4": {
        "graph_wikilinks": True,
        "graph_rerank_first": True,
        "max_chunks_per_doc": 2,
        "graph_max_slots": 4,
    },
    "best+stubs": {"graph_wikilinks": True, "graph_rerank_first": True, "max_chunks_per_doc": 2, "graph_skip_stubs": True},
    "best+stubs+tp": {"graph_wikilinks": True, "graph_rerank_first": True, "max_chunks_per_doc": 2, "graph_skip_stubs": True, "graph_topic_page_degree": 200},
    "best+labels": {"graph_wikilinks": True, "graph_rerank_first": True, "max_chunks_per_doc": 2, "graph_skip_stubs": True, "graph_topic_page_degree": 200, "graph_labels": True},
    "wiki+rf+slots4": {
        "graph_wikilinks": True,
        "graph_rerank_first": True,
        "graph_max_slots": 4,
    },
}


def _widen(conn: sqlite3.Connection, page: str, gold: set[str]) -> set[str]:
    """Narrow gold plus every note the topic page links by wikilink, and every
    note that links *to* the page. The writers (podcast-digest, security-digest)
    add those links, so this counts digest and podcast notes the clippings-only
    list cannot see. Topic pages themselves are never gold."""
    out = set(gold)
    for (d,) in conn.execute(
        "SELECT dst FROM edges WHERE kind='wikilink' AND resolved=1 AND src=? "
        "UNION SELECT src FROM edges WHERE kind='wikilink' AND resolved=1 AND dst=?",
        (page, page),
    ):
        if not d.startswith("99 topics/") and d != page:
            out.add(d)
    return out


def build_questions(conn: sqlite3.Connection, seed: int) -> list[dict]:
    rng = random.Random(seed)
    qs: list[dict] = []

    rows = conn.execute(
        "SELECT e.src, d.title FROM edges e JOIN docs d ON d.doc_id = e.src "
        "WHERE e.kind='topic' AND e.resolved=1 GROUP BY e.src "
        "HAVING COUNT(DISTINCT e.dst) >= 4 ORDER BY e.src"
    ).fetchall()
    for r in rows:
        gold = {
            x[0]
            for x in conn.execute(
                "SELECT DISTINCT dst FROM edges WHERE kind='topic' AND src=? AND resolved=1",
                (r["src"],),
            )
        }
        qs.append(
            {"set": "topic", "q": f"What have I read about {r['title']}?", "gold": gold,
             "wide": _widen(conn, r["src"], gold)}
        )

    hubs = conn.execute(
        "SELECT e.src, d.title FROM edges e JOIN docs d ON d.doc_id = e.src "
        "WHERE e.kind='wikilink' AND e.resolved=1 AND e.src LIKE '99 topics/%' "
        "AND e.src NOT IN (SELECT src FROM edges WHERE kind='topic') "
        "GROUP BY e.src HAVING COUNT(DISTINCT e.dst) BETWEEN 4 AND 40 ORDER BY e.src"
    ).fetchall()
    rng.shuffle(hubs)
    for r in hubs[:25]:
        gold = {
            x[0]
            for x in conn.execute(
                "SELECT DISTINCT dst FROM edges WHERE kind='wikilink' AND src=? "
                "AND resolved=1 AND dst NOT LIKE '99 topics/%'",
                (r["src"],),
            )
        }
        if len(gold) >= 4:
            qs.append(
                {"set": "hub", "q": f"What have I read about {r['title']}?", "gold": gold,
                 "wide": _widen(conn, r["src"], gold)}
            )

    notes = conn.execute(
        "SELECT doc_id, title FROM docs WHERE (doc_id LIKE '12 daily-dig%' "
        "OR doc_id LIKE '11 podcasts/%') AND doc_id NOT LIKE '%digest%'"
    ).fetchall()
    notes = [n for n in notes if n["title"] and len(re.findall(r"[A-Za-z]{3,}", n["title"])) >= 3]
    rng.shuffle(notes)
    for n in notes[:40]:
        qs.append({"set": "control", "q": n["title"], "gold": {n["doc_id"]}})
    return qs


def score(hits_docs: list[str], gold: set[str], k: int) -> tuple[float, float]:
    seen: list[str] = []
    for d in hits_docs:
        if d not in seen:
            seen.append(d)
    found = len(gold & set(seen))
    recall = found / min(len(gold), k)
    rr = next((1 / (i + 1) for i, d in enumerate(seen) if d in gold), 0.0)
    return min(recall, 1.0), rr


_JUDGE_SYSTEM = (
    "You judge search results for a personal note vault. For each numbered "
    "passage, rate how well it answers or is about the user's question: "
    "0 = not about it, 1 = partly relevant or tangential, 2 = clearly about it. "
    "Reply with one line per passage in the form `N: grade`, for every passage, "
    "and nothing else."
)


async def judge(cfg: Settings, question: str, hits, cache: dict) -> list[int]:
    """Grade each returned chunk 0-2 with the *generation* model — deliberately
    not the rerank model, which would be grading its own homework."""
    import litellm

    from vault_ask.rerank import parse_grades

    need = [h for h in hits if (question, h.chunk_id) not in cache]
    if need:
        lines = [f"Question: {question}", "", "Passages:"]
        for i, h in enumerate(need, 1):
            lines.append(f"[{i}] {h.title}\n{' '.join(h.body.split())[:1000]}")
        for attempt in range(3):
            resp = await litellm.acompletion(
                model=cfg.models.generation,
                messages=[
                    {"role": "system", "content": _JUDGE_SYSTEM},
                    {"role": "user", "content": "\n".join(lines)},
                ],
                api_key=cfg.openrouter_api_key.get_secret_value(),
                temperature=0,
                timeout=60,
            )
            grades = parse_grades(resp.choices[0].message.content or "", len(need))
            if grades is not None and all(g <= 2 for g in grades):
                break
        else:
            grades = [0] * len(need)
        for h, g in zip(need, grades):
            cache[(question, h.chunk_id)] = g
    return [cache[(question, h.chunk_id)] for h in hits]


def _with(cfg: Settings, **over) -> Settings:
    return cfg.model_copy(update={"retrieval": cfg.retrieval.model_copy(update=over)})


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sets", default="topic,hub,control")
    ap.add_argument("--judge", action="store_true",
                    help="LLM-grade every returned chunk (topic and hub sets) and report precision")
    args = ap.parse_args()

    cfg = load_settings(args.config)
    if not cfg.models.embedding_base_url:
        print("models.embedding_base_url is unset; see OLLAMA-SETUP.md", file=sys.stderr)
        return 2
    conn = connect(cfg.index.db_path, embedding_dim=cfg.models.embedding_dim)
    conn.row_factory = sqlite3.Row
    questions = [q for q in build_questions(conn, args.seed) if q["set"] in args.sets.split(",")]
    k = cfg.retrieval.final_top_k

    cache: dict[tuple, str] = {}
    real = rerank_mod._complete

    async def cached(c, question, hits):
        key = (question, tuple(h.chunk_id for h in hits))
        if key not in cache:
            cache[key] = await real(c, question, hits)
        return cache[key]

    rerank_mod._complete = cached  # type: ignore[assignment]
    _ = ask_mod  # retrieve() resolves rerank() at call time

    names = [v for v in args.variants.split(",") if v]
    sets = sorted({q["set"] for q in questions})
    print("questions: " + ", ".join(f"{s}={sum(q['set']==s for q in questions)}" for s in sets))
    results: dict[str, dict[str, list[tuple[float, float, int]]]] = {}
    jcache: dict = {}
    wide: dict[str, dict[str, list[float]]] = {}
    #: variant -> set -> [(returned, useful, strong, graph_returned, graph_useful)]
    judged: dict[str, dict[str, list[tuple[int, int, int, int, int]]]] = {}
    for name in names:
        vcfg = _with(cfg, **VARIANTS[name])
        results[name] = {s: [] for s in sets}
        for q in questions:
            hits = await ask_mod.retrieve(conn, vcfg, q["q"], allow_web=False)
            docs = [h.doc_id for h in hits]
            r, rr = score(docs, q["gold"], k)
            results[name][q["set"]].append((r, rr, sum(h.source == "graph" for h in hits)))
            if "wide" in q:
                wide.setdefault(name, {}).setdefault(q["set"], []).append(
                    score(docs, q["wide"], k)[0]
                )
            if args.judge and q["set"] in ("topic", "hub"):
                gr = await judge(cfg, q["q"], hits, jcache)
                gi = [i for i, h in enumerate(hits) if h.source == "graph"]
                judged.setdefault(name, {}).setdefault(q["set"], []).append(
                    (len(hits), sum(g >= 1 for g in gr), sum(g == 2 for g in gr),
                     len(gi), sum(gr[i] >= 1 for i in gi))
                )
        print(f"  ran {name}", file=sys.stderr)

    def mean(xs):
        return sum(xs) / len(xs) if xs else 0.0

    head = f"{'variant':<16}" + "".join(f"{s+' recall':>14}{s+' MRR':>12}" for s in sets) + f"{'graph/ans':>11}"
    print("\n" + head)
    print("-" * len(head))
    for name in names:
        row = f"{name:<16}"
        g = []
        for s in sets:
            rs = results[name][s]
            row += f"{mean([x[0] for x in rs]):>14.3f}{mean([x[1] for x in rs]):>12.3f}"
            g += [x[2] for x in rs]
        row += f"{mean(g):>11.2f}"
        print(row)
    print("\nWidened right answers (topic page's list + notes it links + notes linking to it)")
    hw = f"{'variant':<22}{'topic wide recall':>19}{'hub wide recall':>17}"
    print(hw)
    print("-" * len(hw))
    for name in names:
        print(f"{name:<22}{mean(wide[name].get('topic', [])):>19.3f}"
              f"{mean(wide[name].get('hub', [])):>17.3f}")
    wsz = [len(q["wide"]) for q in questions if "wide" in q]
    print(f"(right-answer set sizes: median {sorted(wsz)[len(wsz)//2]}, "
          f"share above {k}: {sum(x > k for x in wsz)/len(wsz):.0%})")
    if judged:
        print("\nLLM-judged answers (per answer, averaged over questions; 'useful' = grade>=1,"
              " 'strong' = grade 2)")
        h2 = f"{'variant':<22}{'set':<7}{'returned':>9}{'useful':>8}{'strong':>8}{'precision':>10}{'graph ret':>10}{'graph useful':>13}"
        print(h2)
        print("-" * len(h2))
        for name in names:
            for s_ in ("topic", "hub"):
                rows = judged.get(name, {}).get(s_)
                if not rows:
                    continue
                n = len(rows)
                ret = sum(r[0] for r in rows)
                use = sum(r[1] for r in rows)
                gret = sum(r[3] for r in rows)
                guse = sum(r[4] for r in rows)
                print(f"{name:<22}{s_:<7}{ret/n:>9.1f}{use/n:>8.1f}{sum(r[2] for r in rows)/n:>8.1f}"
                      f"{use/max(ret,1):>10.2f}{gret/n:>10.2f}"
                      f"{(guse/gret if gret else float('nan')):>13.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
