"""Pictorial comparison graphs (Plotly + 300-DPI Matplotlib PNG export).

Visualizes Basic RAG (Slate Grey #64748B) vs. Agentic RAG (Cobalt Blue #0F4C81)
with Emerald (#10B981) highlights for improvement deltas.
"""

import io

import matplotlib
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Use a non-interactive backend so PNG rendering never opens GUI windows in Streamlit.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASIC_COLOR = "#64748B"      # Slate Grey
AGENTIC_COLOR = "#0F4C81"    # Cobalt Blue
EMERALD_COLOR = "#10B981"    # Improvement Highlight

METRIC_LABELS = [
    ("retrieval_relevance", "Retrieval Relevance"),
    ("citation_coverage", "Citation Coverage"),
    ("grounding_score", "Faithfulness / Grounding"),
    ("completeness_score", "Completeness"),
    ("hallucination_safety", "Hallucination Safety"),
]


def build_scorecard_bar_chart(
    basic_metrics: dict, agentic_metrics: dict
) -> go.Figure:
    """Build Chart 1: Grouped Bar Chart comparing the 5 core quality metrics."""
    labels = [label for _, label in METRIC_LABELS]
    basic_vals = [float(basic_metrics.get(key, 0.0)) for key, _ in METRIC_LABELS]
    agentic_vals = [float(agentic_metrics.get(key, 0.0)) for key, _ in METRIC_LABELS]

    fig = go.Figure(
        data=[
            go.Bar(
                name="Basic RAG",
                x=labels,
                y=basic_vals,
                marker_color=BASIC_COLOR,
                text=[f"{v:.1f}%" for v in basic_vals],
                textposition="outside",
            ),
            go.Bar(
                name="Agentic RAG (CRAG)",
                x=labels,
                y=agentic_vals,
                marker_color=AGENTIC_COLOR,
                text=[f"{v:.1f}%" for v in agentic_vals],
                textposition="outside",
            ),
        ]
    )

    fig.update_layout(
        title="Basic RAG vs. Agentic RAG — Quality Scorecard",
        barmode="group",
        yaxis=dict(title="Score (%)", range=[0, 115]),
        xaxis=dict(title="Evaluation Dimension"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=20, t=70, b=40),
        height=400,
    )
    return fig


def build_capability_radar_chart(
    basic_metrics: dict, agentic_metrics: dict
) -> go.Figure:
    """Build Chart 2: 5-Axis Radar Chart overlaying Basic RAG vs. Agentic RAG."""
    labels = [label for _, label in METRIC_LABELS]
    basic_vals = [float(basic_metrics.get(key, 0.0)) for key, _ in METRIC_LABELS]
    agentic_vals = [float(agentic_metrics.get(key, 0.0)) for key, _ in METRIC_LABELS]

    closed_labels = labels + [labels[0]]
    closed_basic = basic_vals + [basic_vals[0]]
    closed_agentic = agentic_vals + [agentic_vals[0]]

    fig = go.Figure(
        data=[
            go.Scatterpolar(
                r=closed_basic,
                theta=closed_labels,
                fill="toself",
                name="Basic RAG",
                line=dict(color=BASIC_COLOR, width=2),
                fillcolor="rgba(100, 116, 139, 0.22)",
            ),
            go.Scatterpolar(
                r=closed_agentic,
                theta=closed_labels,
                fill="toself",
                name="Agentic RAG (CRAG)",
                line=dict(color=AGENTIC_COLOR, width=2.5),
                fillcolor="rgba(15, 76, 129, 0.25)",
            ),
        ]
    )

    fig.update_layout(
        title="Multi-Dimensional Capability Comparison",
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
        margin=dict(l=50, r=50, t=80, b=40),
        height=400,
    )
    return fig


def build_quality_latency_chart(
    basic_metrics: dict, agentic_metrics: dict
) -> go.Figure:
    """Build Chart 3: Overall Quality Score vs. Response Latency & Retry Count."""
    basic_quality = float(basic_metrics.get("overall_quality", 0.0))
    agentic_quality = float(agentic_metrics.get("overall_quality", 0.0))
    basic_latency = float(basic_metrics.get("latency_sec", 0.0))
    agentic_latency = float(agentic_metrics.get("latency_sec", 0.0))
    basic_retries = int(basic_metrics.get("retry_count", 0))
    agentic_retries = int(agentic_metrics.get("retry_count", 0))

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Overall Quality Score (%)",
            "Quality vs. Latency (seconds & retries)",
        ),
    )

    fig.add_trace(
        go.Bar(
            x=["Basic RAG", "Agentic RAG (CRAG)"],
            y=[basic_quality, agentic_quality],
            marker_color=[BASIC_COLOR, AGENTIC_COLOR],
            text=[f"{basic_quality:.1f}%", f"{agentic_quality:.1f}%"],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=[basic_latency],
            y=[basic_quality],
            mode="markers+text",
            name="Basic RAG",
            marker=dict(size=18, color=BASIC_COLOR),
            text=[f"Basic RAG ({basic_latency:.2f}s, {basic_retries} retries)"],
            textposition="top center",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=[agentic_latency],
            y=[agentic_quality],
            mode="markers+text",
            name="Agentic RAG (CRAG)",
            marker=dict(size=20, color=AGENTIC_COLOR, line=dict(width=2, color=EMERALD_COLOR)),
            text=[f"Agentic RAG ({agentic_latency:.2f}s, {agentic_retries} retries)"],
            textposition="bottom center",
        ),
        row=1,
        col=2,
    )

    max_lat = max(basic_latency, agentic_latency, 1.0)
    fig.update_yaxes(title_text="Overall Quality (%)", range=[0, 115], row=1, col=1)
    fig.update_yaxes(title_text="Overall Quality (%)", range=[0, 115], row=1, col=2)
    fig.update_xaxes(title_text="Response Time (seconds)", range=[0, max_lat * 1.35], row=1, col=2)

    fig.update_layout(
        title="Quality vs. Latency Tradeoff",
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1),
        margin=dict(l=40, r=30, t=90, b=40),
        height=380,
    )
    return fig


def build_benchmark_bar_chart(df: pd.DataFrame) -> go.Figure | None:
    """Build a Grouped Benchmark Bar Chart from `eval/eval_results.csv`."""
    if df is None or df.empty:
        return None

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if not numeric_cols:
        return None

    # Keep 0-100 quality metrics on the primary bar chart when present;
    # latency_sec and retry_count are visualized separately in the tradeoff chart.
    quality_cols = [
        c for c in numeric_cols if c not in ("latency_sec", "retry_count")
    ] or numeric_cols

    pretty_names = {
        "retrieval_relevance": "Retrieval Relevance",
        "citation_coverage": "Citation Coverage",
        "grounding_score": "Faithfulness / Grounding",
        "completeness_score": "Completeness",
        "hallucination_safety": "Hallucination Safety",
        "overall_quality": "Overall Quality",
    }
    x_labels = [pretty_names.get(c, c) for c in quality_cols]

    label_cols = [c for c in df.columns if c not in numeric_cols]
    mode_col = next(
        (c for c in label_cols if c.lower() in ("mode", "system", "pipeline", "rag_type")),
        label_cols[0] if label_cols else None,
    )

    fig = go.Figure()

    # Format A: rows correspond to systems/modes (e.g., Basic RAG vs Agentic RAG)
    if mode_col:
        grouped = df.groupby(mode_col, sort=False)[quality_cols].mean()
        for row_label, row_values in grouped.iterrows():
            name = str(row_label)
            color = AGENTIC_COLOR if "agentic" in name.lower() else BASIC_COLOR
            vals = [float(row_values[c]) for c in quality_cols]
            suffix = "%" if max(vals, default=0.0) > 1.5 else ""
            fig.add_trace(
                go.Bar(
                    name=name,
                    x=x_labels,
                    y=vals,
                    marker_color=color,
                    text=[f"{v:.1f}{suffix}" for v in vals],
                    textposition="outside",
                )
            )
    else:
        # Format B: numeric columns only (plot mean per metric)
        vals = [float(df[c].mean()) for c in quality_cols]
        fig.add_trace(
            go.Bar(
                name="Benchmark Mean",
                x=x_labels,
                y=vals,
                marker_color=AGENTIC_COLOR,
                text=[f"{v:.1f}" for v in vals],
                textposition="outside",
            )
        )

    all_vals = [float(v) for trace in fig.data for v in trace.y]
    y_max = 115 if max(all_vals, default=0.0) > 1.5 else 1.2

    fig.update_layout(
        title="Benchmark Evaluation — Basic RAG vs. Agentic RAG",
        barmode="group",
        yaxis=dict(title="Metric Score", range=[0, y_max]),
        xaxis=dict(title="Evaluation Metric"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=20, t=70, b=40),
        height=420,
    )
    return fig


def build_category_comparison_chart(df: pd.DataFrame) -> go.Figure | None:
    """Build a per-category/per-question Overall Quality comparison chart."""
    if df is None or df.empty:
        return None
    if not {"mode", "category", "overall_quality"}.issubset(df.columns):
        return None

    fig = go.Figure()
    for mode_name, group_df in df.groupby("mode", sort=False):
        color = AGENTIC_COLOR if "agentic" in str(mode_name).lower() else BASIC_COLOR
        vals = [float(v) for v in group_df["overall_quality"]]
        fig.add_trace(
            go.Bar(
                name=str(mode_name),
                x=group_df["category"].tolist(),
                y=vals,
                marker_color=color,
                text=[f"{v:.1f}%" for v in vals],
                textposition="outside",
            )
        )

    fig.update_layout(
        title="Per-Question Overall Quality — Basic RAG vs. Agentic RAG",
        barmode="group",
        yaxis=dict(title="Overall Quality (%)", range=[0, 115]),
        xaxis=dict(title="Benchmark Scenario"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=20, t=70, b=40),
        height=390,
    )
    return fig


def export_comparison_chart_png(
    basic_metrics: dict, agentic_metrics: dict, query: str
) -> bytes:
    """Render a crisp 300-DPI Matplotlib comparison summary PNG for report/PPT export."""
    labels = [label.replace(" / ", "\n/ ") for _, label in METRIC_LABELS]
    basic_vals = [float(basic_metrics.get(key, 0.0)) for key, _ in METRIC_LABELS]
    agentic_vals = [float(agentic_metrics.get(key, 0.0)) for key, _ in METRIC_LABELS]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.8), dpi=300)
    fig.patch.set_facecolor("white")

    # Left subplot: 5-Metric Grouped Scorecard
    x = list(range(len(labels)))
    width = 0.36
    bars_basic = ax1.bar(
        [i - width / 2 for i in x],
        basic_vals,
        width=width,
        label="Basic RAG",
        color=BASIC_COLOR,
    )
    bars_agentic = ax1.bar(
        [i + width / 2 for i in x],
        agentic_vals,
        width=width,
        label="Agentic RAG (CRAG)",
        color=AGENTIC_COLOR,
    )

    ax1.set_title("Quality Scorecard (0–100%)", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Score (%)")
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="upper right")

    for bar in list(bars_basic) + list(bars_agentic):
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.8,
            f"{h:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    # Right subplot: Overall Quality vs. Latency & Retries
    b_qual = float(basic_metrics.get("overall_quality", 0.0))
    a_qual = float(agentic_metrics.get("overall_quality", 0.0))
    b_lat = float(basic_metrics.get("latency_sec", 0.0))
    a_lat = float(agentic_metrics.get("latency_sec", 0.0))
    b_ret = int(basic_metrics.get("retry_count", 0))
    a_ret = int(agentic_metrics.get("retry_count", 0))

    ax2.scatter(b_lat, b_qual, s=220, color=BASIC_COLOR, label="Basic RAG", zorder=4)
    ax2.scatter(
        a_lat,
        a_qual,
        s=260,
        color=AGENTIC_COLOR,
        edgecolors=EMERALD_COLOR,
        linewidths=2.2,
        label="Agentic RAG (CRAG)",
        zorder=5,
    )
    ax2.annotate(
        f"Basic RAG\n{b_qual:.1f}% | {b_lat:.2f}s | {b_ret} retries",
        (b_lat, b_qual),
        textcoords="offset points",
        xytext=(0, 14),
        ha="center",
        fontsize=8.5,
        color=BASIC_COLOR,
        fontweight="bold",
    )
    ax2.annotate(
        f"Agentic RAG\n{a_qual:.1f}% | {a_lat:.2f}s | {a_ret} retries",
        (a_lat, a_qual),
        textcoords="offset points",
        xytext=(0, -28),
        ha="center",
        fontsize=8.5,
        color=AGENTIC_COLOR,
        fontweight="bold",
    )

    delta_q = a_qual - b_qual
    sign = "+" if delta_q >= 0 else ""
    ax2.text(
        0.5,
        0.06,
        f"Overall Quality Delta: {sign}{delta_q:.1f}%",
        transform=ax2.transAxes,
        ha="center",
        fontsize=9.5,
        fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=EMERALD_COLOR if delta_q >= 0 else BASIC_COLOR, edgecolor="none"),
    )

    max_lat = max(b_lat, a_lat, 1.0)
    ax2.set_title("Quality vs. Latency Tradeoff", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xlim(0, max_lat * 1.4)
    ax2.set_ylim(0, 118)
    ax2.set_xlabel("Response Time (seconds)")
    ax2.set_ylabel("Overall Quality Score (%)")
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    short_query = (query[:90] + "...") if len(query) > 90 else query
    fig.suptitle(
        f"Basic RAG vs. Agentic RAG Comparison\nQuery: {short_query}",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()
