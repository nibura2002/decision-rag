"""Command line.

DecisionRAG (retriever-free retrieval with Jev):
  ingest        download the statutes, build the provision corpus and the document tree
  ask           navigate the tree for one question, then answer with Claude (if configured)
  build-retrieval-set, eval-retrieval     retrieval set (single/multi/no gold) and DecisionRAG vs BM25
  build-generation-set, eval-generation   answer-quality set and graded generation runs

Earlier compliance PoC (truth tables over BM25 retrieval):
  decide, eval-decisions
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter
from pathlib import Path

import typer

from decision_rag.config import get_settings
from decision_rag.factory import (
    build_bm25,
    build_client,
    build_compliance,
    build_generator,
    build_navigator,
)
from decision_rag.ingest.egov import LAWS, fetch_law
from decision_rag.ingest.parse import parse_law, write_corpus
from decision_rag.ingest.ppc import PPC_DOCS, PPC_SECTOR_DOCS, fetch_pdf, parse_ppc
from decision_rag.models import DecisionResult
from decision_rag.navigation.evaluate import abstained, mean_scores, score_ranking, wilson
from decision_rag.navigation.generate import GenerationError
from decision_rag.navigation.navigator import NavigationResult, top_ids
from decision_rag.navigation.tree import build_tree
from decision_rag.questions import NAV_BUDGET

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )


# --------------------------------------------------------------------------- ingest


@app.command()
def ingest(
    force: bool = typer.Option(False, help="Re-download even if cached"),
    sector: bool = typer.Option(
        False, help="Also the sector / public-sector guidelines and Q&A (about 2x the corpus)"
    ),
) -> None:
    """Download statutes (e-Gov) and PPC guidelines/Q&A (PDF); build the corpus and the tree."""
    settings = get_settings()
    provisions = []
    for source in LAWS:
        path = fetch_law(source, settings.raw_dir, force=force)
        parsed = parse_law(source, json.loads(path.read_text(encoding="utf-8")))
        typer.echo(f"{source.abbrev}: {len(parsed)} passages")
        provisions.extend(parsed)
    tree = build_tree(provisions, settings.raw_dir)

    for doc in PPC_DOCS + (PPC_SECTOR_DOCS if sector else ()):
        parsed, groups, articles = parse_ppc(doc, fetch_pdf(doc, settings.raw_dir, force=force))
        typer.echo(f"{doc.title}: {len(parsed)} passages, {len(articles)} sections")
        provisions.extend(parsed)
        tree.groups.extend(groups)
        tree.articles.update({a.id: a for a in articles})

    count = write_corpus(provisions, settings.corpus_path)
    tree.save(settings.tree_path)
    typer.echo(
        f"wrote {count} provisions to {settings.corpus_path}; tree: {len(tree.groups)} groups, "
        f"{len(tree.articles)} articles -> {settings.tree_path}"
    )


# --------------------------------------------------------------------------- DecisionRAG


async def _navigate(questions: list[str], tree: Path | None = None) -> list[NavigationResult]:
    settings = get_settings()
    client = build_client(settings)
    try:
        navigator = build_navigator(settings, client, tree)
        return list(await asyncio.gather(*(navigator.navigate(q) for q in questions)))
    finally:
        await client.aclose()


@app.command()
def ask(
    question: str,
    show_trace: bool = typer.Option(False, "--trace", help="Show every level's scores"),
) -> None:
    """Answer a question: navigate the statute tree with Jev, then generate with Claude."""
    settings = get_settings()
    [result] = asyncio.run(_navigate([question]))
    k = NAV_BUDGET["answer_passages"]

    answerable = "-" if result.answerable is None else f"{result.answerable:.2f}"
    typer.secho(f"\n検索結果（上位{k}件） answerable={answerable}", bold=True)
    for p in result.passages[:k]:
        choice = f" choice={p.choice:.2f}" if p.choice is not None else ""
        typer.echo(f"  binary={p.binary:.2f}{choice}  {p.label} {p.caption}")
    if show_trace:
        for level, nodes in result.trace.items():
            typer.echo(f"\n[{level}] scored {len(nodes)}")
            for n in nodes[:12]:
                typer.echo(f"  {n.score:.2f}  {n.label}")
    typer.echo(f"\nJev requests: {len(result.jev_requests)}")

    async def _generate():
        generator = build_generator(settings)
        try:
            return await generator.generate(result, k)
        finally:
            await generator.aclose()

    try:
        answer = asyncio.run(_generate())
    except GenerationError as error:
        typer.secho(f"\n回答生成はスキップしました: {error}", fg="yellow")
        return
    typer.secho(f"\n回答 ({answer.model})", bold=True)
    typer.echo(answer.text)


# --------------------------------------------------------------------------- evaluation sets


def _claude_judge(settings):
    from decision_rag.evals.claude import ClaudeJSON

    return ClaudeJSON(
        api_key=settings.anthropic_api_key,
        model=settings.anthropic_model,
        cache_dir=settings.data_dir / "claude_cache",
    )


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


@app.command("build-retrieval-set")
def build_retrieval_set(
    out: Path = typer.Option(Path("data/eval/retrieval_set.jsonl")),
    n_single: int = 80,
    n_multi: int = 60,
    n_none_batches: int = 9,
    target_single: int = 50,
    target_multi: int = 40,
    target_none: int = 25,
    seed: int = typer.Option(20261201, help="Sampling seed; use a new one for a held-out set"),
    exclude_set: Path | None = typer.Option(None, help="Existing set to stay disjoint from"),
    pool_tree: Path | None = typer.Option(None, help="Extra tree whose navigator joins the pool"),
    id_prefix: str = "",
) -> None:
    """Draft questions with Claude, pool DecisionRAG+BM25 top-10, judge every pooled passage."""
    from decision_rag.evals import retrieval_set as rs

    settings = get_settings()

    async def _run():
        client, claude = build_client(settings), _claude_judge(settings)
        try:
            navigator = build_navigator(settings, client)
            navigators = [navigator]
            if pool_tree:
                navigators.append(build_navigator(settings, client, pool_tree))
            corpus = list(navigator.corpus.values())
            options: dict = {}
            if exclude_set:
                earlier = _read_jsonl(exclude_set)
                options["exclude"] = frozenset(
                    i for c in earlier for i in [*c["source_ids"], *c["gold"]]
                )
                options["avoid_questions"] = tuple(
                    c["question"] for c in earlier if c["category"] == "none"
                )
            if seed != rs.SEED or id_prefix:
                options.update(seed=seed, id_prefix=id_prefix)
            cases, stats = await rs.build(
                claude,
                navigators,
                build_bm25(settings),
                corpus,
                n_single=n_single,
                n_multi=n_multi,
                n_none_batches=n_none_batches,
                targets={"single": target_single, "multi": target_multi, "none": target_none},
                **options,
            )
            return cases, stats, navigator.corpus, claude.meter
        finally:
            await client.aclose()
            await claude.aclose()

    cases, stats, corpus, meter = asyncio.run(_run())
    rs.write_jsonl(cases, out)
    review = out.with_name(out.stem + "_review.md")
    review.write_text(rs.review_markdown(cases, corpus), encoding="utf-8")
    typer.echo(f"drafts {stats['drafts']}, labelled {stats['labelled']}")
    typer.echo(f"drafted -> judged: {dict(stats['drafted_vs_final'])}")
    typer.echo(f"selected: {dict(stats['selected'])} -> {out}")
    typer.echo(f"review sample: {review}")
    typer.echo(meter.line())


@app.command("extend-judgements")
def extend_judgements(
    path: Path = typer.Argument(..., help="Retrieval set to extend in place"),
    built_with_tree: list[Path] = typer.Option(
        None, help="Tree(s) whose DecisionRAG top-10 formed the original pool (default: current)"
    ),
) -> None:
    """Judge passages that vector / hybrid search (and the current DecisionRAG) retrieve but
    that were never in the judged pool, then relabel every case from all judgments."""
    from decision_rag.evals import retrieval_set as rs
    from decision_rag.factory import build_baselines

    settings = get_settings()
    cases = _read_jsonl(path)

    async def _run():
        client, claude = build_client(settings), _claude_judge(settings)
        baselines = await build_baselines(settings)
        try:
            current = build_navigator(settings, client)
            original = [build_navigator(settings, client, t) for t in (built_with_tree or [])] or [
                current
            ]
            questions = [c["question"] for c in cases]
            ranked = await baselines.rank(questions)
            now = await asyncio.gather(*(current.navigate(q) for q in questions))
            judged: list[set[str]] = []
            mismatched = 0
            for case, r in zip(cases, ranked, strict=True):
                if "judged" in case:
                    judged.append(set(case["judged"]))
                    continue
                navs = await asyncio.gather(*(n.navigate(case["question"]) for n in original))
                pool = {p.provision_id for nav in navs for p in nav.passages[:10]}
                pool |= set(r["BM25"]) | set(case["source_ids"])
                mismatched += len(pool) != case.get("pool_size", len(pool))
                judged.append(pool | set(case["gold"]) | set(case["related"]))
            llm_runs = _load_llm_runs(path)
            candidates = [
                r["Vector"]
                + r["Hybrid"]
                + [p.provision_id for p in nav.passages[:10]]
                + [i for runs in llm_runs.values() for i in runs.get(q, {}).get("ids", [])]
                for q, r, nav in zip(questions, ranked, now, strict=True)
            ]
            updated, stats = await rs.extend_judgements(
                claude, cases, current.corpus, candidates, judged
            )
            return updated, stats, mismatched, claude.meter
        finally:
            await client.aclose()
            await claude.aclose()
            await baselines.embedder.aclose()

    updated, stats, mismatched, meter = asyncio.run(_run())
    if mismatched:
        typer.secho(
            f"warning: {mismatched} reconstructed pools differ in size from the "
            "original; those cases may re-judge a few passages",
            fg="yellow",
        )
    rs.write_jsonl(updated, path)
    typer.echo(f"newly judged passages: {stats['newly_judged']}, gold added: {stats['gold_added']}")
    typer.echo(f"category changes: {dict(stats['category_changes'])}")
    typer.echo(f"updated {path}")
    typer.echo(meter.line())


@app.command("eval-retrieval")
def eval_retrieval(
    path: Path = typer.Argument(Path("data/eval/retrieval_set.jsonl")),
    out: Path = typer.Option(Path("data/eval/last_retrieval.jsonl")),
    tree: Path | None = typer.Option(None, help="Evaluate with a different tree file"),
) -> None:
    """DecisionRAG vs BM25 / vector / hybrid by category: single, multiple and no gold.

    Vector and hybrid search run when OPENAI_API_KEY is set; otherwise only BM25."""
    settings = get_settings()
    cases = _read_jsonl(path)
    questions = [c["question"] for c in cases]
    results = asyncio.run(_navigate(questions, tree))

    if settings.openai_api_key:
        from decision_rag.factory import build_baselines

        async def _rank():
            baselines = await build_baselines(settings)
            try:
                return await baselines.rank(questions)
            finally:
                await baselines.embedder.aclose()

        rankings = asyncio.run(_rank())
        systems = ["DecisionRAG", "Hybrid", "Vector", "BM25"]
    else:
        bm25 = build_bm25(settings)
        rankings = [{"BM25": [h.provision.id for h in bm25.search(q, 10)]} for q in questions]
        systems = ["DecisionRAG", "BM25"]

    # LLM baselines run with `run-llm-baselines` join when every question has a ranking.
    llm_runs = {
        name: runs
        for name, runs in _load_llm_runs(path).items()
        if all(q in runs for q in questions)
    }
    systems = systems[:1] + list(llm_runs) + systems[1:]

    scores: dict[tuple[str, str], list] = {}
    # abstention: DecisionRAG's companion Noul, or an LLM baseline's `answerable: false`
    abstain: dict[tuple[str, str], list[bool]] = {}
    rows = []
    for case, result, ranked in zip(cases, results, rankings, strict=True):
        q = case["question"]
        ranked = {
            "DecisionRAG": list(top_ids(result, 10)),
            **ranked,
            **{name: runs[q]["ids"] for name, runs in llm_runs.items()},
        }
        declined = {
            "DecisionRAG": abstained(result.answerable),
            **{name: not runs[q]["answerable"] for name, runs in llm_runs.items()},
        }
        row = {
            "case": case,
            "rankings": ranked,
            "answerable": result.answerable,
            "jev_requests": len(result.jev_requests),
        }
        kind = "answerable" if case["gold"] else "none"
        for system, did in declined.items():
            abstain.setdefault((system, kind), []).append(did)
        if case["gold"]:
            for system in systems:
                s = score_ranking(ranked[system], case["gold"])
                scores.setdefault((system, case["category"]), []).append(s)
                row[system] = s.__dict__
        rows.append(row)
    out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )

    metrics = ["hit_at_1", "recall_at_5", "all_gold_at_10", "reciprocal_rank", "ndcg_at_10"]
    header = f"{'':<24}" + "".join(f"{m.replace('_at_', '@'):>14}" for m in metrics)
    for category in ("single", "multi"):
        n = len(scores.get(("DecisionRAG", category), []))
        typer.secho(f"\n{category} gold (n={n})", bold=True)
        typer.echo(header)
        for system in systems:
            means = mean_scores(scores.get((system, category), []))
            typer.echo(f"{system:<24}" + "".join(f"{means.get(m, 0):>14.2f}" for m in metrics))
        hits = sum(s.hit_at_1 for s in scores.get(("DecisionRAG", category), []))
        lo, hi = wilson(hits, n)
        typer.echo(f"  DecisionRAG Hit@1 95% CI [{lo:.2f}, {hi:.2f}]")
    typer.secho("\nabstention (the score-based retrievers always return a ranking)", bold=True)
    for system in ["DecisionRAG", *llm_runs]:
        none, ans = abstain.get((system, "none"), []), abstain.get((system, "answerable"), [])
        typer.echo(
            f"  {system:<14} no-gold declined {sum(none)}/{len(none)}   "
            f"answerable declined {sum(ans)}/{len(ans)}"
        )
    jev = sum(r["jev_requests"] for r in rows) / len(rows)
    typer.echo(f"\nJev requests per question: {jev:.1f}; per-case results: {out}")


def _llm_runs_path(set_path: Path, system: str) -> Path:
    return set_path.parent / "llm_runs" / f"{set_path.stem}.{system}.jsonl"


def _load_llm_runs(set_path: Path) -> dict[str, dict[str, dict]]:
    """{system: {question: ranking}} for every LLM baseline already run on this set."""
    out: dict[str, dict[str, dict]] = {}
    for system, name in (("rerank", "LLM rerank"), ("long_context", "Long context")):
        path = _llm_runs_path(set_path, system)
        if path.exists():
            out[name] = {r["question"]: r["ranking"] for r in _read_jsonl(path)}
    return out


@app.command("run-llm-baselines")
def run_llm_baselines(
    path: Path = typer.Argument(Path("data/eval/heldout_retrieval_set.jsonl")),
    systems: str = typer.Option(
        "rerank,long_context", help="Comma-separated: rerank, long_context"
    ),
    limit: int = typer.Option(0, help="Only the first N questions (0 = all)"),
) -> None:
    """Run the LLM baselines (Claude rerank of vector top-30; whole-corpus long context) live,
    recording each ranking with its latency and cost."""
    import statistics
    import time as _time

    from decision_rag.evals.benchmark import EMBED_PRICE
    from decision_rag.factory import build_baselines
    from decision_rag.index.llm import (
        RERANK_CANDIDATES,
        SHARD_TOKEN_BUDGET,
        ClaudeReranker,
        LongContextRetriever,
        ShardedLongContext,
        estimated_tokens,
    )
    from decision_rag.ingest.parse import load_corpus

    settings = get_settings()
    cases = _read_jsonl(path)
    cases = cases[:limit] if limit else cases
    corpus = load_corpus(settings.corpus_path)
    record_dir = settings.data_dir / "llm_cache"
    common = {
        "api_key": settings.anthropic_api_key,
        "model": settings.anthropic_model,
        "record_dir": record_dir,
    }

    async def _rerank():
        baselines = await build_baselines(settings)
        reranker = ClaudeReranker(concurrency=6, **common)
        try:

            async def one(q: str):
                before = baselines.embedder.tokens_used
                started = _time.perf_counter()
                qv = (await baselines.embedder.embed([q]))[0]
                hits = baselines.dense.search(qv, RERANK_CANDIDATES)
                seconds = _time.perf_counter() - started
                usd = (baselines.embedder.tokens_used - before) / 1e6 * EMBED_PRICE
                return await reranker.rank(q, [p for p, _ in hits], seconds, usd)

            return await asyncio.gather(*(one(c["question"]) for c in cases))
        finally:
            await reranker.aclose()
            await baselines.embedder.aclose()

    async def _long_context():
        if estimated_tokens(corpus) <= SHARD_TOKEN_BUDGET:
            retriever = LongContextRetriever(corpus, concurrency=4, **common)
        else:
            retriever = ShardedLongContext(corpus, concurrency=4, **common)
            sizes = []
            for shard in retriever.shards:  # count_tokens is free; check before paying
                counted = await shard.client.messages.count_tokens(
                    model=settings.anthropic_model,
                    system=shard.system,
                    messages=[{"role": "user", "content": "x"}],
                )
                sizes.append(counted.input_tokens)
            typer.echo(f"long context: {len(sizes)} shards, tokens {sizes}")
            if max(sizes) > 1_000_000 - 20_000:
                raise typer.Exit("a shard does not fit the context window")
        try:
            first = await retriever.rank(cases[0]["question"])  # writes the prompt cache
            rest = await asyncio.gather(*(retriever.rank(c["question"]) for c in cases[1:]))
            return [first, *rest]
        finally:
            await retriever.aclose()

    runners = {"rerank": _rerank, "long_context": _long_context}
    for system in [s.strip() for s in systems.split(",") if s.strip()]:
        rankings = asyncio.run(runners[system]())
        out = _llm_runs_path(path, system)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            "".join(
                json.dumps(
                    {"question": c["question"], "ranking": r.model_dump()}, ensure_ascii=False
                )
                + "\n"
                for c, r in zip(cases, rankings, strict=True)
            ),
            encoding="utf-8",
        )
        secs = sorted(r.seconds for r in rankings)
        typer.echo(
            f"{system}: n={len(rankings)} p50 {statistics.median(secs):.2f}s "
            f"p90 {secs[min(len(secs) - 1, int(len(secs) * 0.9))]:.2f}s "
            f"${statistics.fmean(r.usd for r in rankings):.4f}/query "
            f"(total ${sum(r.usd for r in rankings):.2f}) "
            f"invalid ids {sum(r.invalid_ids for r in rankings)} -> {out}"
        )


@app.command("bench-retrieval")
def bench_retrieval(
    path: Path = typer.Argument(Path("data/eval/heldout_retrieval_set.jsonl")),
    limit: int = typer.Option(0, help="Only the first N questions (0 = all)"),
    index_build: bool = typer.Option(False, help="Also re-embed the corpus to time the index"),
    out: Path = typer.Option(Path("data/eval/bench_retrieval.json")),
) -> None:
    """Live single-query latency and cost: DecisionRAG vs hybrid / vector / BM25."""
    from decision_rag.evals import benchmark
    from decision_rag.factory import build_baselines
    from decision_rag.ingest.parse import load_corpus

    settings = get_settings()
    questions = [c["question"] for c in _read_jsonl(path)]
    questions = questions[:limit] if limit else questions

    async def _run():
        client = build_client(settings)
        baselines = await build_baselines(settings)
        try:
            navigator = build_navigator(settings, client)
            report = {"per_query": await benchmark.run(questions, navigator, baselines)}
            if index_build:
                report["index_build"] = await benchmark.index_build(
                    load_corpus(settings.corpus_path), baselines
                )
            return report
        finally:
            await client.aclose()
            await baselines.embedder.aclose()

    report = asyncio.run(_run())
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    typer.echo(
        f"{'':<14}{'p50 s':>8}{'p90 s':>8}{'mean s':>8}{'calls':>7}{'$/query':>11}{'$/1k':>9}"
    )
    for name, r in report["per_query"].items():
        typer.echo(
            f"{name:<14}{r['p50_s']:>8.3f}{r['p90_s']:>8.3f}{r['mean_s']:>8.3f}"
            f"{r['api_calls_per_query']:>7}{r['usd_per_query']:>11.6f}"
            f"{r['usd_per_1000_queries']:>9.3f}"
        )
    if "index_build" in report:
        typer.echo(f"index build: {json.dumps(report['index_build'], ensure_ascii=False)}")
    typer.echo(f"-> {out}")


@app.command("build-generation-set")
def build_generation_set(
    retrieval_set: Path = typer.Argument(Path("data/eval/retrieval_set.jsonl")),
    out: Path = typer.Option(Path("data/eval/generation_set.jsonl")),
    single: int = 25,
    multi: int = 20,
    none: int = 15,
) -> None:
    """Reference key points (from gold passages only) for a subset of the retrieval set."""
    from decision_rag.evals import generation as gen
    from decision_rag.ingest.parse import load_corpus

    settings = get_settings()
    corpus = {p.id: p for p in load_corpus(settings.corpus_path)}

    async def _run():
        claude = _claude_judge(settings)
        try:
            rows = await gen.build_set(
                claude,
                _read_jsonl(retrieval_set),
                corpus,
                {"single": single, "multi": multi, "none": none},
            )
            return rows, claude.meter
        finally:
            await claude.aclose()

    rows, meter = asyncio.run(_run())
    out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    typer.echo(f"{len(rows)} cases -> {out}")
    typer.echo(meter.line())


@app.command("eval-generation")
def eval_generation(
    path: Path = typer.Argument(Path("data/eval/generation_set.jsonl")),
    run_name: str = typer.Option("", help="Output folder under data/eval/generation_runs/"),
) -> None:
    """Run navigation + answer generation on the set and grade every answer."""
    import time as _time

    from decision_rag.evals import generation as gen

    settings = get_settings()
    out_dir = (
        settings.data_dir
        / "eval"
        / "generation_runs"
        / (run_name or _time.strftime("%Y%m%d-%H%M%S"))
    )

    async def _run():
        client, claude, generator = (
            build_client(settings),
            _claude_judge(settings),
            build_generator(settings),
        )
        try:
            navigator = build_navigator(settings, client)
            summary = await gen.run(
                _read_jsonl(path), navigator, generator, claude, navigator.corpus, out_dir
            )
            return summary, claude.meter
        finally:
            await client.aclose()
            await claude.aclose()
            await generator.aclose()

    summary, meter = asyncio.run(_run())
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))
    typer.echo(f"\nper-case results: {out_dir / 'results.jsonl'}")
    typer.echo(f"judge {meter.line()}")


# --------------------------------------------------------------------------- compliance PoC


async def _decide(scenarios: list[str]) -> list[DecisionResult]:
    settings = get_settings()
    client = build_client(settings)
    try:
        pipeline = build_compliance(settings, client)
        return list(await asyncio.gather(*(pipeline.decide(s) for s in scenarios)))
    finally:
        await client.aclose()


@app.command()
def decide(
    scenario: str, as_json: bool = typer.Option(False, "--json", help="Full result as JSON")
) -> None:
    """(Compliance PoC) Decide one scenario with the truth tables."""
    [result] = asyncio.run(_decide([scenario]))
    if as_json:
        typer.echo(result.model_dump_json(indent=2))
        return
    typer.secho(f"\n判定: {result.outcome.value}  (topic={result.topic})", bold=True)
    typer.echo(result.summary)
    for title, items in (("理由", result.reasons), ("条件・必要な対応", result.conditions)):
        if items:
            typer.echo(f"\n{title}:")
            for r in items:
                typer.echo(f"  - [{r.rule}] {r.message}")
    if result.unresolved:
        typer.echo("\n要確認事項:")
        for u in result.unresolved:
            typer.echo(f"  - {u}")
    typer.echo("\n根拠条文:")
    for c in result.citations:
        typer.echo(f"  - {c.label} {c.caption} ({c.source})")


@app.command("eval-decisions")
def eval_decisions(
    path: Path = typer.Argument(Path("data/eval/scenarios.jsonl")),
    out: Path = typer.Option(Path("data/eval/last_run.jsonl"), help="Per-case results"),
) -> None:
    """(Compliance PoC) Topic and outcome accuracy on labelled scenarios."""
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    results = asyncio.run(_decide([c["scenario"] for c in cases]))
    outcome_ok = 0
    confusion: Counter[tuple[str, str]] = Counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for case, result in zip(cases, results, strict=True):
            ok = result.outcome.value == case["expected_outcome"]
            outcome_ok += ok
            confusion[(case["expected_outcome"], result.outcome.value)] += 1
            typer.echo(
                f"{'OK ' if ok else 'NG '}{case['id']:<32} "
                f"expected={case['expected_outcome']:<26} got={result.outcome.value}"
            )
            f.write(
                json.dumps(
                    {"case": case, "result": result.model_dump(mode="json")}, ensure_ascii=False
                )
                + "\n"
            )
    typer.secho(f"\noutcome accuracy: {outcome_ok}/{len(cases)}", bold=True)


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run the HTTP API."""
    import uvicorn

    uvicorn.run("decision_rag.api:app", host=host, port=port)


if __name__ == "__main__":
    app()
