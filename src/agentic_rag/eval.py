"""Evaluation harness.

Each eval example is a JSON object with:
  - question: str
  - relevant_doc_ids: list[str]   # the docs whose chunks should appear in retrieval
  - reference_answer: str         # short ground-truth used for LLM-as-judge

Run with:
  python -m agentic_rag.eval --eval-set data/eval/eval_set.jsonl
  python -m agentic_rag.eval --mode hybrid_rerank --no-judge
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

from rich.console import Console
from rich.table import Table

from agentic_rag.config import settings
from agentic_rag.llm import generate
from agentic_rag.pipeline import answer as baseline_answer
from agentic_rag.retriever import Mode, retrieve

console = Console()


@dataclass
class EvalExample:
    question: str
    relevant_doc_ids: list[str]
    reference_answer: str
    metadata: dict = field(default_factory=dict)


def load_eval_set(path: Path) -> list[EvalExample]:
    items: list[EvalExample] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        obj = json.loads(line)
        items.append(
            EvalExample(
                question=obj["question"],
                relevant_doc_ids=obj.get("relevant_doc_ids", []),
                reference_answer=obj.get("reference_answer", ""),
                metadata=obj.get("metadata", {}),
            )
        )
    return items


def _hit_at_k(retrieved_doc_ids: list[str], relevant: set[str], k: int) -> float:
    return 1.0 if any(d in relevant for d in retrieved_doc_ids[:k]) else 0.0


def _reciprocal_rank(retrieved_doc_ids: list[str], relevant: set[str]) -> float:
    for i, d in enumerate(retrieved_doc_ids, start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def _recall_at_k(retrieved_doc_ids: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return float("nan")
    top = set(retrieved_doc_ids[:k])
    return len(top & relevant) / len(relevant)


JUDGE_PROMPT = """You are evaluating whether a candidate answer faithfully matches a reference answer for a job-search assistant.

Reference answer: {reference}

Candidate answer: {candidate}

Score the candidate on a 0-1 scale:
- 1.0 — substantively correct and grounded; no unsupported claims
- 0.5 — partially correct or partially grounded
- 0.0 — wrong, hallucinated, or refused without good reason

Respond with ONLY a JSON object: {{"score": <float>, "reason": "<short reason>"}}"""


def faithfulness_judge(reference: str, candidate: str) -> tuple[float, str]:
    if not reference:
        return float("nan"), "no reference"
    result = generate(
        question=JUDGE_PROMPT.format(reference=reference, candidate=candidate),
        contexts=[],
        max_tokens=200,
    )
    raw = result.text.strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1:
        return float("nan"), f"unparsed: {raw[:120]}"
    try:
        obj = json.loads(raw[start : end + 1])
        return float(obj.get("score", float("nan"))), str(obj.get("reason", ""))
    except json.JSONDecodeError:
        return float("nan"), f"unparsed: {raw[:120]}"


@dataclass
class ExampleResult:
    question: str
    mode: Mode
    retrieved_doc_ids: list[str]
    answer: str
    hit_at_5: float
    hit_at_10: float
    mrr_at_10: float
    recall_at_10: float
    faithfulness: float
    retrieval_latency_s: float
    total_latency_s: float
    cost_usd: float


def evaluate(
    eval_set: list[EvalExample],
    mode: Mode = "hybrid",
    judge: bool = True,
    top_k: int = 10,
) -> list[ExampleResult]:
    results: list[ExampleResult] = []
    for ex in eval_set:
        t0 = time.perf_counter()
        retrieved = retrieve(ex.question, mode=mode, top_k=top_k)
        retrieval_latency = time.perf_counter() - t0

        retrieved_doc_ids = [c.doc_id for c in retrieved]
        relevant = set(ex.relevant_doc_ids)
        hit5 = _hit_at_k(retrieved_doc_ids, relevant, 5)
        hit10 = _hit_at_k(retrieved_doc_ids, relevant, 10)
        mrr = _reciprocal_rank(retrieved_doc_ids, relevant)
        recall10 = _recall_at_k(retrieved_doc_ids, relevant, 10)

        ans = ""
        cost = 0.0
        faithfulness = float("nan")
        if judge:
            trace = baseline_answer(ex.question, mode=mode)
            ans = trace.answer
            cost = trace.llm.cost_usd()
            score, _ = faithfulness_judge(ex.reference_answer, ans)
            faithfulness = score

        results.append(
            ExampleResult(
                question=ex.question,
                mode=mode,
                retrieved_doc_ids=retrieved_doc_ids,
                answer=ans,
                hit_at_5=hit5,
                hit_at_10=hit10,
                mrr_at_10=mrr,
                recall_at_10=recall10,
                faithfulness=faithfulness,
                retrieval_latency_s=retrieval_latency,
                total_latency_s=time.perf_counter() - t0,
                cost_usd=cost,
            )
        )
    return results


def _safe_mean(xs: list[float]) -> float:
    xs = [x for x in xs if x == x]
    return statistics.mean(xs) if xs else float("nan")


def aggregate(results: list[ExampleResult]) -> dict:
    return {
        "n": len(results),
        "hit@5": round(_safe_mean([r.hit_at_5 for r in results]), 3),
        "hit@10": round(_safe_mean([r.hit_at_10 for r in results]), 3),
        "mrr@10": round(_safe_mean([r.mrr_at_10 for r in results]), 3),
        "recall@10": round(_safe_mean([r.recall_at_10 for r in results]), 3),
        "faithfulness": round(_safe_mean([r.faithfulness for r in results]), 3),
        "retrieval_latency_s_p50": round(
            statistics.median([r.retrieval_latency_s for r in results]), 3
        ),
        "total_latency_s_p50": round(
            statistics.median([r.total_latency_s for r in results]), 3
        ),
        "cost_usd_total": round(sum(r.cost_usd for r in results), 4),
    }


def render_summary(agg: dict) -> None:
    table = Table(title="Eval summary")
    for k in agg:
        table.add_column(k)
    table.add_row(*[str(v) for v in agg.values()])
    console.print(table)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-set", type=Path, default=Path("data/eval/eval_set.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("eval_results/latest.json"))
    parser.add_argument(
        "--mode",
        choices=["dense", "bm25", "hybrid", "hybrid_rerank"],
        default="hybrid",
    )
    parser.add_argument("--no-judge", action="store_true", help="skip generation + LLM judge")
    args = parser.parse_args()

    eval_set = load_eval_set(args.eval_set)
    console.print(f"Loaded {len(eval_set)} eval examples; mode={args.mode}")
    results = evaluate(eval_set, mode=args.mode, judge=not args.no_judge)
    agg = aggregate(results)
    render_summary(agg)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "mode": args.mode,
                "summary": agg,
                "eval_set": str(args.eval_set),
                "config": {
                    "embedding_model": settings.embedding_model,
                    "reranker_model": settings.reranker_model,
                    "top_k": settings.top_k,
                    "rrf_k": settings.rrf_k,
                },
                "examples": [
                    {
                        "question": r.question,
                        "retrieved_doc_ids": r.retrieved_doc_ids,
                        "hit@5": r.hit_at_5,
                        "mrr@10": r.mrr_at_10,
                        "recall@10": r.recall_at_10,
                        "faithfulness": r.faithfulness,
                    }
                    for r in results
                ],
            },
            indent=2,
        )
    )
    console.print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
