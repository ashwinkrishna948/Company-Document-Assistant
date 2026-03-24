"""
Visualization — Charts and HTML Report
=======================================
Generates matplotlib charts from pipeline answers and produces
a self-contained HTML report for submission / review.

Chart type is auto-detected from question keywords:
  trend / growth / year-over-year  →  line chart
  segment / breakdown / product    →  horizontal bar chart
  risk / factor / challenge        →  ranked list bar chart
  geographic / region              →  horizontal bar chart
  default (no numbers found)       →  no chart produced

Numbers are extracted from answer text using regex patterns for
common financial notation: $52.3B, $394.3 billion, 14%, 1,234.
"""

from __future__ import annotations

import base64
import re
import textwrap
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUTPUT_DIR = Path("output")


# ── Number extraction ─────────────────────────────────────────────────────────

def _extract_numbers(text: str) -> list[tuple[str, float]]:
    """Return list of (label_snippet, numeric_value) from answer text."""
    results: list[tuple[str, float]] = []

    # Match patterns like "$52.3 billion", "$5.1B", "$394.3M", "14%", "1,234"
    pattern = re.compile(
        r"([\w\s\-/]+?)"                       # label before number
        r"\$?\s*([\d,]+(?:\.\d+)?)\s*"         # number
        r"(billion|million|trillion|B|M|T|%)?" # optional suffix
        ,
        re.I,
    )

    for m in pattern.finditer(text):
        label = m.group(1).strip()[-40:]        # last 40 chars as label
        val   = float(m.group(2).replace(",", ""))
        suffix = (m.group(3) or "").lower()

        if suffix in ("billion", "b"):
            val *= 1e9
        elif suffix in ("million", "m"):
            val *= 1e6
        elif suffix in ("trillion", "t"):
            val *= 1e12

        if val > 0:
            results.append((label, val))

    return results[:8]   # cap at 8 data points


def _detect_chart_type(question: str) -> str:
    q = question.lower()
    if any(w in q for w in ("trend", "growth", "year-over-year", "yoy", "over time", "past")):
        return "line"
    if any(w in q for w in ("risk", "factor", "challenge", "threat")):
        return "bar_h"
    if any(w in q for w in ("segment", "breakdown", "product", "geographic", "region", "division")):
        return "bar_h"
    return "bar_h"


# ── Chart generators ──────────────────────────────────────────────────────────

def _line_chart(labels: list[str], values: list[float], title: str, path: Path):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(len(values)), values, marker="o", color="#2563eb", linewidth=2)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([textwrap.fill(l, 15) for l in labels], fontsize=8)
    ax.set_title(title, fontsize=11, pad=10)
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, _: f"${x/1e9:.1f}B" if x >= 1e9 else f"{x:,.0f}")
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _bar_chart(labels: list[str], values: list[float], title: str, path: Path):
    fig, ax = plt.subplots(figsize=(8, max(3, len(labels) * 0.5 + 1)))
    colors = ["#2563eb"] * len(values)
    ax.barh(
        [textwrap.fill(l, 25) for l in labels],
        values,
        color=colors,
    )
    ax.set_title(title, fontsize=11, pad=10)
    ax.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, _: f"${x/1e9:.1f}B" if x >= 1e9 else f"{x:,.0f}")
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ── Public API ────────────────────────────────────────────────────────────────

def generate_visualization(
    question:  str,
    answer:    str,
    q_index:   int = 0,
    out_dir:   Path | None = None,
) -> Optional[Path]:
    """
    Generate a chart for the given Q&A pair. Returns the saved path or None
    if no numeric data could be extracted from the answer.
    """
    out_dir = out_dir or OUTPUT_DIR
    out_dir.mkdir(exist_ok=True)

    numbers = _extract_numbers(answer)
    if len(numbers) < 2:
        return None

    labels = [n[0] for n in numbers]
    values = [n[1] for n in numbers]
    chart_type = _detect_chart_type(question)
    title = textwrap.fill(question, 60)

    slug = re.sub(r"[^\w]", "_", question[:50].lower()).strip("_")
    path = out_dir / f"q{q_index:02d}_{slug}.png"

    try:
        if chart_type == "line":
            _line_chart(labels, values, title, path)
        else:
            _bar_chart(labels, values, title, path)
        return path
    except Exception:
        return None


def generate_html_report(
    results:   list[dict],
    doc_title: str,
    out_path:  Path,
) -> Path:
    """
    Generate a self-contained HTML report from Q&A results.
    Each result dict: {question, answer, provider, model, sources, chart_path}.
    """
    def _img_tag(path: Path | None) -> str:
        if not path or not Path(path).exists():
            return ""
        data = base64.b64encode(Path(path).read_bytes()).decode()
        return f'<img src="data:image/png;base64,{data}" style="max-width:100%;margin-top:12px;">'

    def _sources_html(sources: list[dict]) -> str:
        if not sources:
            return ""
        items = "".join(
            f"<li>{s.get('source','?')} · p.{s.get('page','?')} — {s.get('section','')}</li>"
            for s in sources
        )
        return f"<ul style='font-size:0.82em;color:#555;margin:6px 0 0 0'>{items}</ul>"

    cards = ""
    for i, r in enumerate(results, 1):
        answer_html = r.get("answer", "").replace("\n", "<br>")
        cards += f"""
        <div style="background:#fff;border:1px solid #e5e7eb;border-radius:8px;
                    padding:20px;margin-bottom:20px;box-shadow:0 1px 3px rgba(0,0,0,.06)">
          <div style="font-size:0.78em;color:#6b7280;margin-bottom:4px">
            Q{i} · {r.get('provider','')}/{r.get('model','')}
          </div>
          <div style="font-weight:600;margin-bottom:10px">{r.get('question','')}</div>
          <div style="font-size:0.92em;line-height:1.6">{answer_html}</div>
          {_sources_html(r.get('sources', []))}
          {_img_tag(r.get('chart_path'))}
        </div>
        """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{doc_title} — Company Documents Assistant</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
          max-width: 860px; margin: 40px auto; padding: 0 20px; color: #111; }}
  h1   {{ font-size: 1.4em; border-bottom: 2px solid #2563eb; padding-bottom: 8px; }}
  h2   {{ font-size: 1em; color: #374151; margin: 0 0 16px; }}
</style>
</head>
<body>
  <h1>Company Documents Assistant Agent</h1>
  <h2>{doc_title}</h2>
  {cards}
</body>
</html>"""

    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path
