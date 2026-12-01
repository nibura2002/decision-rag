"""Wire settings, corpus, index and clients into the pipelines."""

from __future__ import annotations

from pathlib import Path

from decision_rag.config import Settings
from decision_rag.index.bm25 import BM25Index
from decision_rag.ingest.parse import load_corpus
from decision_rag.jev.client import JevClient
from decision_rag.navigation.generate import AnswerGenerator
from decision_rag.navigation.navigator import DecisionNavigator
from decision_rag.navigation.tree import DocumentTree
from decision_rag.pipeline import DecisionRAG as CompliancePipeline


def build_client(settings: Settings) -> JevClient:
    return JevClient(
        api_key=settings.typesafe_api_key,
        model=settings.typesafe_model,
        cache_dir=settings.cache_dir,
        mode=settings.jev_mode,
        timeout_s=settings.jev_timeout_s,
        max_concurrency=settings.jev_max_concurrency,
    )


def build_navigator(
    settings: Settings, client: JevClient, tree_path: Path | None = None
) -> DecisionNavigator:
    corpus = {p.id: p for p in load_corpus(settings.corpus_path)}
    tree = DocumentTree.load(tree_path or settings.tree_path)
    return DecisionNavigator(tree=tree, corpus=corpus, judge=client)


def build_generator(settings: Settings) -> AnswerGenerator:
    return AnswerGenerator(api_key=settings.anthropic_api_key, model=settings.anthropic_model)


def build_bm25(settings: Settings) -> BM25Index:
    return BM25Index(load_corpus(settings.corpus_path))


def build_compliance(settings: Settings, client: JevClient) -> CompliancePipeline:
    """The earlier PoC: compliance decisions (truth tables) over BM25-retrieved provisions."""
    return CompliancePipeline(
        index=build_bm25(settings),
        judge=client,
        top_k=settings.retrieval_top_k,
        model=settings.typesafe_model,
    )


async def build_baselines(settings: Settings):
    """BM25, vector (OpenAI embeddings) and hybrid rankers. Caller closes `.embedder`."""
    from decision_rag.index.dense import Baselines, DenseIndex, OpenAIEmbedder

    corpus = load_corpus(settings.corpus_path)
    embedder = OpenAIEmbedder(
        api_key=settings.openai_api_key,
        model=settings.embedding_model,
        cache_dir=settings.embeddings_dir,
    )
    dense = await DenseIndex.build(corpus, embedder)
    return Baselines(BM25Index(corpus), dense, embedder)
