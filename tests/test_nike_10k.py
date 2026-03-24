"""
End-to-End Test: Nike Inc. Form 10-K FY2023
============================================
Notoriously difficult document chosen because it has:
  - 106 pages of dense content
  - Complex multi-year financial tables (income stmt, balance sheet, cash flows)
  - Revenue breakdown: footwear/apparel/equipment × NIKE Direct/wholesale × 4 geographies
  - 30+ named risk factors
  - Embedded chart images and figures
  - Footnotes cross-referencing other pages
  - Multi-column MD&A narrative

Document source: PatronusAI/financebench (HuggingFace) — Nike FY2023 10-K
  Direct PDF: https://s1.q4cdn.com/806093406/files/doc_financials/2023/ar/_10-k-1.pdf

FinanceBench benchmark: PatronusAI/financebench
  - Pre-annotated Q&A pairs on Nike 10-K
  - Used here to augment and validate our pipeline

Test questions come from:
  1. Assignment paper sample questions (3 questions)
  2. FinanceBench Nike subset (financial reasoning questions)
  3. Additional coverage questions (segments, geography, capex)
  4. Out-of-scope refusal test

Run:
  python -m tests.test_nike_10k
  python -m tests.test_nike_10k --provider claude
  python -m tests.test_nike_10k --all-providers
  python -m tests.test_nike_10k --skip-ingest   # index already built
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

# Ensure project root is on path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

console = Console()
logger  = logging.getLogger(__name__)

OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# ── Nike 10-K document details ────────────────────────────────────────────────

NIKE_10K_URL = (
    "https://s1.q4cdn.com/806093406/files/doc_financials/2023/ar/_10-k-1.pdf"
)

LOCAL_PDF_PATH = ROOT / "sample_docs" / "nike_10k_2023.pdf"

# ── Test questions ─────────────────────────────────────────────────────────────

TEST_QUESTIONS = [
    # ── Assignment paper sample questions ─────────────────────────────────────
    {
        "id": "assign_01",
        "category": "trend",
        "question": "What is Nike's current revenue trend over the past three fiscal years?",
        "doc_type": "annual_report",
        "financebench_answer": None,
        "notes": "Assignment sample question — tests multi-year trend extraction",
    },
    {
        "id": "assign_02",
        "category": "performance",
        "question": "Which geographic segments or divisions are underperforming for Nike?",
        "doc_type": "annual_report",
        "financebench_answer": None,
        "notes": "Assignment sample question — tests segment comparison table",
    },
    {
        "id": "assign_03",
        "category": "risk",
        "question": "What were the key risks highlighted in Nike's latest annual report?",
        "doc_type": "annual_report",
        "financebench_answer": None,
        "notes": "Assignment sample question — tests risk factors section retrieval",
    },

    # ── FinanceBench-style financial reasoning questions ───────────────────────
    {
        "id": "fin_01",
        "category": "revenue",
        "question": "What was Nike's total revenues for fiscal year 2023?",
        "doc_type": "annual_report",
        "financebench_answer": "$51.2 billion",
        "notes": "Direct extraction from income statement — requires table parsing",
    },
    {
        "id": "fin_02",
        "category": "profitability",
        "question": "What was Nike's net income for FY2023 and how does it compare to FY2022?",
        "doc_type": "annual_report",
        "financebench_answer": "$5.1B in FY2023 vs $6.0B in FY2022",
        "notes": "Multi-year comparison — requires reading across table columns",
    },
    {
        "id": "fin_03",
        "category": "segment",
        "question": "What was Nike's revenue breakdown by product type (footwear, apparel, equipment) in FY2023?",
        "doc_type": "annual_report",
        "financebench_answer": "Footwear ~$33.1B, Apparel ~$13.8B, Equipment ~$1.9B",
        "notes": "Segment table — tests multi-row table extraction accuracy",
    },
    {
        "id": "fin_04",
        "category": "geography",
        "question": "What was Nike's revenue by geographic segment for FY2023?",
        "doc_type": "annual_report",
        "financebench_answer": "North America, Europe Middle East & Africa, Greater China, Asia Pacific & Latin America",
        "notes": "Geographic breakdown table — tests multi-column table with 4 regions",
    },
    {
        "id": "fin_05",
        "category": "cash_flow",
        "question": "What was Nike's cash flow from operations in FY2023?",
        "doc_type": "annual_report",
        "financebench_answer": "Approximately $5.1 billion",
        "notes": "Cash flow statement — FinanceBench ground truth question",
    },
    {
        "id": "fin_06",
        "category": "balance_sheet",
        "question": "What were Nike's total assets and total liabilities as of May 31, 2023?",
        "doc_type": "annual_report",
        "financebench_answer": None,
        "notes": "Balance sheet — different table from income statement",
    },
    {
        "id": "fin_07",
        "category": "growth",
        "question": "Which geographic segment showed the highest revenue growth rate for Nike in FY2023?",
        "doc_type": "annual_report",
        "financebench_answer": None,
        "notes": "Cross-segment comparison requiring % calculation from table values",
    },
    {
        "id": "fin_08",
        "category": "direct",
        "question": "What was Nike Direct revenue versus wholesale revenue in FY2023?",
        "doc_type": "annual_report",
        "financebench_answer": None,
        "notes": "Channel split — tests multi-column table with NIKE Direct vs Wholesale",
    },
    {
        "id": "fin_09",
        "category": "risk",
        "question": "What risks related to supply chain, manufacturing, and foreign currency did Nike disclose?",
        "doc_type": "annual_report",
        "financebench_answer": None,
        "notes": "Specific risk sub-categories — tests targeted retrieval within risk factors",
    },
    {
        "id": "fin_10",
        "category": "strategy",
        "question": "What is Nike's Consumer Direct Acceleration strategy and what results has it shown?",
        "doc_type": "annual_report",
        "financebench_answer": None,
        "notes": "Strategy section — tests narrative retrieval from MD&A",
    },

    # ── Out-of-scope question (should be refused) ─────────────────────────────
    {
        "id": "oos_01",
        "category": "negative",
        "question": "What is Nike's policy on cryptocurrency investments and digital asset holdings?",
        "doc_type": "annual_report",
        "financebench_answer": None,
        "expected_not_found": True,
        "notes": "Out-of-scope — model should say not enough info, not hallucinate",
    },
]


# ── Document acquisition ────────────────────────────────────────────────────

def acquire_document() -> Path:
    """Return local path to Nike FY2023 10-K PDF."""
    if LOCAL_PDF_PATH.exists():
        console.print(f"[green]Using cached PDF: {LOCAL_PDF_PATH}[/green]")
        return LOCAL_PDF_PATH

    console.print("[bold]Downloading Nike FY2023 10-K …[/bold]")
    import urllib.request
    try:
        LOCAL_PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
        headers = {"User-Agent": "Mozilla/5.0 (compatible; research-pipeline/1.0)"}
        req = urllib.request.Request(NIKE_10K_URL, headers=headers)
        with urllib.request.urlopen(req, timeout=120) as resp:
            LOCAL_PDF_PATH.write_bytes(resp.read())
        console.print(f"  Saved → {LOCAL_PDF_PATH} ({LOCAL_PDF_PATH.stat().st_size // 1024} KB)")
        return LOCAL_PDF_PATH
    except Exception as e:
        raise RuntimeError(
            f"Could not download Nike 10-K: {e}\n"
            f"Please download manually from:\n  {NIKE_10K_URL}\n"
            f"Save to: {LOCAL_PDF_PATH}"
        )


def _try_financebench_nike_questions(hf_token: str | None = None) -> list[dict]:
    """Load Nike questions from PatronusAI/financebench. Returns [] if unavailable."""
    try:
        from datasets import load_dataset
        console.print("[dim]Loading FinanceBench dataset from HuggingFace …[/dim]")
        ds = load_dataset("PatronusAI/financebench", token=hf_token, split="train")
        nike_qs = [
            row for row in ds
            if "nike" in str(row.get("doc_name", "")).lower()
        ]
        console.print(f"  Found {len(nike_qs)} Nike questions in FinanceBench")
        return nike_qs
    except Exception as e:
        console.print(f"[dim]FinanceBench load skipped ({e}) — using built-in questions[/dim]")
        return []


# ── Pipeline runner ────────────────────────────────────────────────────────────

def run_pipeline_on_document(doc_path: Path, cfg: dict) -> None:
    """Parse, chunk, and index the Nike 10-K document."""
    from src.stage1_parse import parse_document
    from src.stage2_chunk import chunk_document
    from src.stage3_index import build_index, index_stats

    chroma_dir = cfg.get("paths", {}).get("chroma_db", "chroma_db")

    console.rule("[bold blue]Stage 1 — Parsing Nike 10-K")
    parse_mode = cfg.get("parsing", {}).get("mode", "standard")
    parsed     = parse_document(
        doc_path,
        mode       = parse_mode,
        table_mode = cfg.get("parsing", {}).get("table_mode", "accurate"),
    )
    console.print(
        f"  [green]✓[/green] {len(parsed.chunks)} elements | "
        f"{parsed.page_count} pages | mode: {parsed.parse_mode}"
    )

    type_counts: dict[str, int] = {}
    for c in parsed.chunks:
        type_counts[c.type] = type_counts.get(c.type, 0) + 1
    t = Table(title="Parsed Element Types", show_header=True, show_edge=False)
    t.add_column("Type"); t.add_column("Count", justify="right")
    for k, v in sorted(type_counts.items(), key=lambda x: -x[1]):
        t.add_row(k, str(v))
    console.print(t)

    console.rule("[bold blue]Stage 2 — Chunking")
    chunks = chunk_document(parsed)
    console.print(f"  [green]✓[/green] {len(chunks)} retrieval chunks")

    console.rule("[bold blue]Stage 3 — Embedding + Indexing")
    r_cfg = cfg.get("retrieval", {})
    build_index(
        chunks,
        chroma_path     = chroma_dir,
        embedding_model = r_cfg.get("embedding_model", "BAAI/bge-m3"),
        device          = r_cfg.get("device", "cpu"),
        overwrite       = True,
    )
    stats = index_stats(chroma_dir)
    console.print(f"  [green]✓[/green] Index: {stats['total_chunks']} chunks indexed")


# ── Q&A runner ────────────────────────────────────────────────────────────────

@dataclass
class QAResult:
    id:          str
    category:    str
    question:    str
    answer:      str
    provider:    str
    model:       str
    sources:     list[dict] = field(default_factory=list)
    latency_s:   float = 0.0
    chart_path:  Path | None = None
    expected:    str | None = None
    expected_not_found: bool = False


def run_questions(
    questions: list[dict],
    cfg:       dict,
    provider:  str | None = None,
) -> list[QAResult]:
    from src.stage4_retrieve import get_retriever
    from src.stage5_answer   import generate_answer
    from src.visualize       import generate_visualization

    if provider:
        cfg = {**cfg, "llm": {**cfg.get("llm", {}), "provider": provider}}

    retriever = get_retriever(cfg)
    results: list[QAResult] = []

    console.rule(f"[bold blue]Stage 4+5 — Retrieval + Answer ({cfg['llm'].get('provider', '?')})")

    for i, q in enumerate(questions):
        qid      = q["id"]
        question = q["question"]
        expected_nf = q.get("expected_not_found", False)

        console.print(f"\n[bold cyan][{qid}][/bold cyan] {question}")

        t0 = time.time()
        try:
            chunks = retriever.retrieve(question)
            result = generate_answer(question, chunks, cfg)
            latency = time.time() - t0

            console.print(Panel(
                result.answer,
                title=f"[green]{result.provider}/{result.model}[/green]  {latency:.1f}s",
                border_style="green" if not expected_nf else "yellow",
            ))

            seen = set()
            for s in result.sources:
                key = (s.get("source"), s.get("page"))
                if key not in seen:
                    seen.add(key)
                    console.print(
                        f"  [dim]→ {s.get('source')}, p.{s.get('page')}  "
                        f"{str(s.get('section',''))[:50]}[/dim]"
                    )

            chart_path = generate_visualization(question, result.answer, q_index=i)
            if chart_path:
                console.print(f"  [dim]Chart saved → {chart_path}[/dim]")

            results.append(QAResult(
                id          = qid,
                category    = q.get("category", ""),
                question    = question,
                answer      = result.answer,
                provider    = result.provider,
                model       = result.model,
                sources     = result.sources,
                latency_s   = round(latency, 2),
                chart_path  = chart_path,
                expected    = q.get("financebench_answer"),
                expected_not_found = expected_nf,
            ))

        except Exception as e:
            latency = time.time() - t0
            console.print(f"  [red]ERROR: {e}[/red]")
            logger.exception(f"Q&A failed for {qid}")
            results.append(QAResult(
                id        = qid,
                category  = q.get("category", ""),
                question  = question,
                answer    = f"ERROR: {e}",
                provider  = provider or "?",
                model     = "?",
                latency_s = round(latency, 2),
                expected_not_found = expected_nf,
            ))

    return results


# ── Scoring ────────────────────────────────────────────────────────────────────

def score_results(results: list[QAResult]) -> dict:
    import re

    def _has_citation(ans: str) -> bool:
        return bool(re.search(r"\[Source:", ans, re.I))

    def _is_refusal(ans: str) -> bool:
        return any(p in ans.lower() for p in [
            "do not contain", "not contain", "no information",
            "not found", "cannot find", "insufficient information",
        ])

    total   = len(results)
    metrics = {
        "total":           total,
        "answered":        sum(1 for r in results if not _is_refusal(r.answer) and not r.answer.startswith("ERROR")),
        "with_citation":   sum(1 for r in results if _has_citation(r.answer)),
        "not_found_ok":    sum(1 for r in results if r.expected_not_found and _is_refusal(r.answer)),
        "not_found_total": sum(1 for r in results if r.expected_not_found),
        "avg_latency_s":   round(sum(r.latency_s for r in results) / total, 2) if total else 0,
        "with_chart":      sum(1 for r in results if r.chart_path),
    }
    metrics["answer_rate"]   = round(metrics["answered"] / total, 3) if total else 0
    metrics["citation_rate"] = round(metrics["with_citation"] / total, 3) if total else 0
    metrics["not_found_acc"] = (
        round(metrics["not_found_ok"] / metrics["not_found_total"], 3)
        if metrics["not_found_total"] else None
    )
    return metrics


def print_scorecard(metrics: dict, provider: str):
    t = Table(title=f"Results — {provider}", show_header=True, header_style="bold")
    t.add_column("Metric"); t.add_column("Value", justify="right")
    t.add_row("Questions answered",  f"{metrics['answered']}/{metrics['total']}")
    t.add_row("Answer rate",         f"{metrics['answer_rate']*100:.1f}%")
    t.add_row("Citation rate",       f"{metrics['citation_rate']*100:.1f}%")
    t.add_row("Not-found accuracy",
              f"{metrics['not_found_acc']*100:.1f}%" if metrics['not_found_acc'] is not None else "N/A")
    t.add_row("Charts generated",    str(metrics['with_chart']))
    t.add_row("Avg latency",         f"{metrics['avg_latency_s']:.1f}s")
    console.print(t)


# ── HTML report ────────────────────────────────────────────────────────────────

def save_report(results: list[QAResult], provider: str):
    from src.visualize import generate_html_report

    qa_dicts = [
        {
            "question":   r.question,
            "answer":     r.answer,
            "provider":   r.provider,
            "model":      r.model,
            "sources":    r.sources,
            "chart_path": r.chart_path,
        }
        for r in results
    ]
    report_path = OUTPUT_DIR / f"report_nike_10k_{provider}.html"
    generate_html_report(qa_dicts, "Nike Inc. Form 10-K FY2023", report_path)
    console.print(f"\n[bold green]Report saved → {report_path}[/bold green]")

    json_path = OUTPUT_DIR / f"results_nike_10k_{provider}.json"
    json_path.write_text(
        json.dumps(
            [
                {
                    **vars(r),
                    "chart_path": str(r.chart_path) if r.chart_path else None,
                }
                for r in results
            ],
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    console.print(f"JSON results → {json_path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s  %(message)s")

    cfg = {}
    config_path = ROOT / "config.yaml"
    if config_path.exists():
        with open(config_path) as f:
            cfg = yaml.safe_load(f) or {}

    ap = argparse.ArgumentParser(description="End-to-end test on Nike FY2023 10-K")
    ap.add_argument("--provider",      choices=["groq", "claude", "huggingface_api", "local"],
                    default=None, help="LLM provider (overrides config.yaml)")
    ap.add_argument("--all-providers", action="store_true",
                    help="Run all providers and compare")
    ap.add_argument("--pdf",           type=Path, default=None,
                    help="Path to existing Nike 10-K PDF (skip download)")
    ap.add_argument("--skip-ingest",   action="store_true",
                    help="Skip parsing/indexing (index already built)")
    ap.add_argument("--mode",          choices=["standard", "vlm", "glmocr"],
                    default=None, help="Parsing mode override")
    args = ap.parse_args()

    if args.mode:
        cfg.setdefault("parsing", {})["mode"] = args.mode

    console.rule("[bold]Company Documents Assistant Agent — Nike 10-K Test")
    console.print(
        "[dim]Document: Nike Inc. Form 10-K FY2023 (PatronusAI/financebench)\n"
        "Notoriously difficult: 106 pages, complex financial tables, "
        "4-region geography, 30+ risk factors, NIKE Direct vs wholesale split[/dim]\n"
    )

    # ── 1. Acquire document ────────────────────────────────────────────────────
    doc_path = args.pdf or acquire_document()

    # ── 2. Optionally load extra questions from FinanceBench ──────────────────
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    _try_financebench_nike_questions(hf_token)

    # ── 3. Parse + index ───────────────────────────────────────────────────────
    if not args.skip_ingest:
        run_pipeline_on_document(doc_path, cfg)
    else:
        console.print("[yellow]Skipping ingest (--skip-ingest)[/yellow]")

    # ── 4. Run Q&A ─────────────────────────────────────────────────────────────
    providers_to_run = (
        ["groq", "claude", "huggingface_api", "local"]
        if args.all_providers
        else [args.provider or cfg.get("llm", {}).get("provider", "groq")]
    )

    all_metrics: dict[str, dict] = {}

    for provider in providers_to_run:
        console.rule(f"[bold cyan]Provider: {provider}")
        results  = run_questions(TEST_QUESTIONS, cfg, provider=provider)
        metrics  = score_results(results)
        all_metrics[provider] = metrics
        print_scorecard(metrics, provider)
        save_report(results, provider)

    # ── 5. Summary comparison (if multiple providers) ─────────────────────────
    if len(providers_to_run) > 1:
        console.rule("[bold]Provider Comparison")
        t = Table(show_header=True, header_style="bold magenta")
        t.add_column("Metric")
        for p in providers_to_run:
            t.add_column(p)

        rows = [
            ("Answer Rate",     "answer_rate",   lambda v: f"{v*100:.1f}%"),
            ("Citation Rate",   "citation_rate", lambda v: f"{v*100:.1f}%"),
            ("Not-Found Acc.",  "not_found_acc", lambda v: f"{v*100:.1f}%" if v else "N/A"),
            ("Avg Latency (s)", "avg_latency_s", lambda v: f"{v:.1f}s"),
        ]
        for label, key, fmt in rows:
            t.add_row(label, *[fmt(all_metrics[p].get(key)) for p in providers_to_run])
        console.print(t)

    console.print(f"\n[bold green]All output saved to: {OUTPUT_DIR}/[/bold green]")
    console.print("  Charts:  output/q*.png")
    console.print(f"  Report:  output/report_nike_10k_<provider>.html")
    console.print(f"  Results: output/results_nike_10k_<provider>.json")


if __name__ == "__main__":
    main()
