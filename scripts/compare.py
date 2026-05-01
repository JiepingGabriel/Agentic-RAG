"""M3 comparison: baseline pipeline vs agent loop on the same eval set.

The hypothesis: on multi-hop / gap-analysis / refusal queries, the agent's
ability to re-retrieve and self-reflect produces more faithful answers than a
single retrieve-then-generate pass — at the cost of more tokens and latency.

Usage:
  python scripts/compare.py                                   # uses eval_set_hard
  python scripts/compare.py --eval-set data/eval/eval_set.jsonl
  python scripts/compare.py --no-judge                        # skips faithfulness
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

from agentic_rag.agent import run as agent_run
from agentic_rag.eval import (
    _hit_at_k,
    _reciprocal_rank,
    faithfulness_judge,
    load_eval_set,
)
from agentic_rag.pipeline import answer as pipeline_answer

ROOT = Path(__file__).resolve().parents[1]
console = Console()


def _safe_mean(xs: list[float]) -> float:
    xs = [x for x in xs if x == x]
    return statistics.mean(xs) if xs else float("nan")


def _format(value: float) -> str:
    return "—" if value != value else f"{value:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-set", type=Path, default=ROOT / "data/eval/eval_set_hard.jsonl")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "eval_results")
    args = parser.parse_args()

    examples = load_eval_set(args.eval_set)
    console.print(f"Comparing baseline vs agent on {len(examples)} examples")

    rows: list[dict] = []
    for ex in examples:
        relevant = set(ex.relevant_doc_ids)

        # Baseline
        t0 = time.perf_counter()
        base = pipeline_answer(ex.question, mode="hybrid")
        base_latency = time.perf_counter() - t0
        base_doc_ids = [c.doc_id for c in base.retrieved]
        base_hit5 = _hit_at_k(base_doc_ids, relevant, 5) if relevant else float("nan")
        base_mrr = _reciprocal_rank(base_doc_ids, relevant) if relevant else float("nan")
        base_faith = float("nan")
        if not args.no_judge and ex.reference_answer:
            base_faith, _ = faithfulness_judge(ex.reference_answer, base.answer)

        # Agent
        t0 = time.perf_counter()
        ag = agent_run(ex.question)
        ag_latency = time.perf_counter() - t0
        ag_doc_ids: list[str] = []
        for s in ag.steps:
            if s.tool == "retrieve":
                ag_doc_ids.extend(c.doc_id for c in s.output)
        # Dedupe preserving order
        seen: set[str] = set()
        ag_doc_ids_dedup = []
        for d in ag_doc_ids:
            if d not in seen:
                seen.add(d)
                ag_doc_ids_dedup.append(d)
        ag_hit5 = _hit_at_k(ag_doc_ids_dedup, relevant, 5) if relevant else float("nan")
        ag_mrr = _reciprocal_rank(ag_doc_ids_dedup, relevant) if relevant else float("nan")
        ag_faith = float("nan")
        if not args.no_judge and ex.reference_answer:
            ag_faith, _ = faithfulness_judge(ex.reference_answer, ag.answer)

        retrieve_calls = sum(1 for s in ag.steps if s.tool == "retrieve")

        rows.append(
            {
                "question": ex.question,
                "type": ex.metadata.get("type", ""),
                "baseline": {
                    "hit@5": base_hit5,
                    "mrr@10": base_mrr,
                    "faithfulness": base_faith,
                    "latency_s": round(base_latency, 3),
                    "cost_usd": round(base.llm.cost_usd(), 6),
                    "tokens_in": base.llm.input_tokens,
                    "tokens_out": base.llm.output_tokens,
                },
                "agent": {
                    "hit@5": ag_hit5,
                    "mrr@10": ag_mrr,
                    "faithfulness": ag_faith,
                    "latency_s": round(ag_latency, 3),
                    "cost_usd": round(ag.as_llm_result().cost_usd(), 6),
                    "tokens_in": ag.input_tokens,
                    "tokens_out": ag.output_tokens,
                    "retrieve_calls": retrieve_calls,
                    "total_steps": len(ag.steps),
                },
            }
        )

    # Per-row table
    t = Table(title="Baseline vs Agent — per example")
    t.add_column("type", overflow="fold")
    t.add_column("question", overflow="fold", max_width=50)
    t.add_column("base hit@5", justify="right")
    t.add_column("agent hit@5", justify="right")
    t.add_column("base faith", justify="right")
    t.add_column("agent faith", justify="right")
    t.add_column("agent #ret", justify="right")
    t.add_column("Δ latency", justify="right")
    for r in rows:
        d_lat = r["agent"]["latency_s"] - r["baseline"]["latency_s"]
        t.add_row(
            r["type"],
            r["question"][:50] + ("…" if len(r["question"]) > 50 else ""),
            _format(r["baseline"]["hit@5"]),
            _format(r["agent"]["hit@5"]),
            _format(r["baseline"]["faithfulness"]),
            _format(r["agent"]["faithfulness"]),
            str(r["agent"].get("retrieve_calls", 0)),
            f"{d_lat:+.2f}s",
        )
    console.print(t)

    # Aggregate
    agg = {
        "n": len(rows),
        "baseline": {
            "hit@5": round(_safe_mean([r["baseline"]["hit@5"] for r in rows]), 3),
            "mrr@10": round(_safe_mean([r["baseline"]["mrr@10"] for r in rows]), 3),
            "faithfulness": round(_safe_mean([r["baseline"]["faithfulness"] for r in rows]), 3),
            "latency_p50": round(statistics.median([r["baseline"]["latency_s"] for r in rows]), 3),
            "cost_total": round(sum(r["baseline"]["cost_usd"] for r in rows), 4),
        },
        "agent": {
            "hit@5": round(_safe_mean([r["agent"]["hit@5"] for r in rows]), 3),
            "mrr@10": round(_safe_mean([r["agent"]["mrr@10"] for r in rows]), 3),
            "faithfulness": round(_safe_mean([r["agent"]["faithfulness"] for r in rows]), 3),
            "latency_p50": round(statistics.median([r["agent"]["latency_s"] for r in rows]), 3),
            "cost_total": round(sum(r["agent"]["cost_usd"] for r in rows), 4),
            "avg_retrieve_calls": round(
                statistics.mean([r["agent"]["retrieve_calls"] for r in rows]), 2
            ),
        },
    }
    console.rule("[bold]Aggregate")
    console.print_json(json.dumps(agg))

    args.out.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    out_path = args.out / f"compare_{ts}.json"
    out_path.write_text(json.dumps({"summary": agg, "rows": rows}, indent=2))
    console.print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
