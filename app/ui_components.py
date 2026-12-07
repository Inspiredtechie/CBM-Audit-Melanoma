from __future__ import annotations

from pathlib import Path
from typing import Iterable

import plotly.graph_objects as go
import streamlit as st


TEAL = "#0B6E69"
CYAN = "#2C9AB7"
VIOLET = "#7C67A6"
AMBER = "#C9853A"
RED = "#B85C5C"
NAVY = "#142433"
MUTED = "#607486"
WHITE = "#FFFFFF"


def apply_frontend_theme() -> None:
    st.markdown(
        """
        <style>
        :root {
            --navy: #142433;
            --teal: #0B6E69;
            --cyan: #2C9AB7;
            --violet: #7C67A6;
            --amber: #C9853A;
            --red: #B85C5C;
            --muted: #607486;
            --border: #DCE4EB;
            --surface: #FFFFFF;
            --canvas: #F4F7FA;
        }
        html, body, [data-testid="stAppViewContainer"] {
            background: var(--canvas) !important;
            color: var(--navy) !important;
        }
        [data-testid="stHeader"] {
            background: rgba(244,247,250,0.92) !important;
            border-bottom: 1px solid var(--border);
        }
        [data-testid="stSidebar"] {
            background: #FFFFFF !important;
            border-right: 1px solid var(--border);
        }
        [data-testid="stSidebar"] > div:first-child {
            padding-top: 1.15rem;
        }
        .block-container {
            max-width: 1480px;
            padding-top: 1.35rem;
            padding-bottom: 4rem;
        }
        h1, h2, h3, h4, p, label, li, span, div {
            color: var(--navy);
        }
        h1 { font-size: 2rem !important; letter-spacing: -0.03em; }
        h2 { font-size: 1.35rem !important; letter-spacing: -0.02em; }
        h3 { font-size: 1.05rem !important; }
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
            color: var(--muted) !important;
        }
        [data-testid="stMetric"] {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 1rem 1.1rem;
            box-shadow: 0 5px 18px rgba(20,36,51,0.055);
        }
        [data-testid="stMetricLabel"] { color: var(--muted) !important; }
        [data-testid="stMetricValue"] {
            color: var(--navy) !important;
            font-weight: 700;
        }
        [data-testid="stFileUploader"] section {
            background: #FFFFFF !important;
            border: 1.5px dashed #ADC0CF !important;
            border-radius: 16px;
            min-height: 190px;
        }
        [data-testid="stFileUploader"]:hover section {
            border-color: var(--teal) !important;
            background: #F8FBFA !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF !important;
            border: 1px solid var(--border) !important;
            border-radius: 14px;
            box-shadow: 0 5px 18px rgba(20,36,51,0.04);
        }
        [data-testid="stDataFrame"] {
            border: 1px solid var(--border);
            border-radius: 12px;
            overflow: hidden;
        }
        button[kind="primary"] {
            background: var(--teal) !important;
            border: 1px solid #075650 !important;
            border-radius: 10px !important;
            min-height: 44px;
        }
        button[kind="primary"]:hover {
            background: #085F5A !important;
        }
        button[kind="secondary"] {
            border-radius: 10px !important;
            border: 1px solid var(--border) !important;
        }
        [data-testid="stAlert"] {
            border-radius: 12px;
        }
        .ui-card {
            background: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 1.15rem;
            min-height: 118px;
            box-shadow: 0 5px 18px rgba(20,36,51,0.055);
        }
        .ui-card:hover {
            border-color: #BBCAD5;
            transform: translateY(-1px);
            transition: 160ms ease;
        }
        .ui-kicker {
            color: var(--muted);
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }
        .ui-card-title {
            color: var(--navy);
            font-size: 1.05rem;
            font-weight: 750;
            margin: 0.35rem 0 0.25rem;
        }
        .ui-card-copy {
            color: var(--muted);
            font-size: 0.88rem;
            line-height: 1.45;
        }
        .ui-status-row {
            display: flex;
            align-items: center;
            gap: 0.55rem;
            margin: 0.35rem 0;
            color: var(--navy);
            font-size: 0.88rem;
        }
        .ui-status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: var(--teal);
            box-shadow: 0 0 0 4px rgba(11,110,105,0.09);
        }
        .ui-hero {
            background: linear-gradient(135deg, #132936 0%, #1A3E48 72%, #1E5555 100%);
            border-radius: 18px;
            padding: 1.6rem 1.75rem;
            color: #FFFFFF;
            box-shadow: 0 12px 34px rgba(20,36,51,0.14);
        }
        .ui-hero h2, .ui-hero p { color: #FFFFFF !important; }
        .ui-hero p { color: #D7E5EA !important; max-width: 760px; }
        .ui-flow {
            display: grid;
            grid-template-columns: minmax(150px, 1fr) 34px minmax(150px, 1fr) 34px minmax(150px, 1fr) 34px minmax(150px, 1fr);
            align-items: center;
            gap: 0.55rem;
        }
        .ui-flow-node {
            background: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: 13px;
            padding: 0.85rem;
            min-height: 92px;
            text-align: center;
            box-shadow: 0 4px 14px rgba(20,36,51,0.045);
        }
        .ui-flow-arrow {
            color: var(--teal);
            text-align: center;
            font-size: 1.35rem;
        }
        @media (max-width: 760px) {
            .block-container { padding-left: 0.8rem; padding-right: 0.8rem; }
            .ui-flow { grid-template-columns: 1fr; }
            .ui-flow-arrow { transform: rotate(90deg); }
            .ui-hero { padding: 1.25rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand(project_root: Path) -> None:
    st.sidebar.markdown(
        """
        <div style="display:flex;align-items:center;gap:.65rem;margin-bottom:.8rem;">
          <div style="width:38px;height:38px;border-radius:11px;background:#0B6E69;
                      display:grid;place-items:center;color:white;font-weight:800;">DA</div>
          <div>
            <div style="font-size:.92rem;font-weight:750;line-height:1.15;">DermAI Research</div>
            <div style="font-size:.72rem;color:#607486;">Dual-system verification</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cbm_ok = (project_root / "cbm_inference" / "checkpoints" / "concept_predictor.pth").is_file()
    auditor_ok = (
        project_root
        / "outputs"
        / "independent_auditor_phase3"
        / "efficientnet_b0_20261122T132840Z_seed43"
        / "best_checkpoint.pth"
    ).is_file()
    st.sidebar.markdown("**System status**")
    st.sidebar.markdown(
        f"""
        <div class="ui-status-row"><span class="ui-status-dot"></span>
        CBM checkpoint {"available" if cbm_ok else "missing"}
        </div>
        <div class="ui-status-row"><span class="ui-status-dot" style="background:#7C67A6"></span>
        Auditor checkpoint {"available" if auditor_ok else "missing"}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.caption(
        "Academic research prototype — not clinically validated."
    )


def page_header(title: str, description: str) -> None:
    st.markdown(
        f"""
        <div style="display:flex;align-items:flex-end;justify-content:space-between;
                    gap:1rem;margin:.15rem 0 1.1rem;">
          <div>
            <div class="ui-kicker">Unified research workspace</div>
            <h1 style="margin:.15rem 0 0;">{title}</h1>
            <p style="margin:.35rem 0 0;color:#607486;">{description}</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def system_card(kicker: str, title: str, copy: str) -> None:
    st.markdown(
        f"""
        <div class="ui-card">
          <div class="ui-kicker">{kicker}</div>
          <div class="ui-card-title">{title}</div>
          <div class="ui-card-copy">{copy}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def architecture_flow() -> None:
    st.markdown(
        """
        <div class="ui-flow">
          <div class="ui-flow-node"><b>Original image</b><br><span style="color:#607486;font-size:.78rem;">RGB dermoscopy</span></div>
          <div class="ui-flow-arrow">→</div>
          <div class="ui-flow-node"><b>CBM + Auditor</b><br><span style="color:#607486;font-size:.78rem;">Independent inference</span></div>
          <div class="ui-flow-arrow">→</div>
          <div class="ui-flow-node"><b>Verification engine</b><br><span style="color:#607486;font-size:.78rem;">Compatibility comparison</span></div>
          <div class="ui-flow-arrow">→</div>
          <div class="ui-flow-node"><b>Unified assessment</b><br><span style="color:#607486;font-size:.78rem;">Evidence and uncertainty</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def probability_chart(
    probabilities: dict[str, float],
    title: str,
    color: str = TEAL,
) -> None:
    labels = list(probabilities)
    values = [float(probabilities[label]) for label in labels]
    figure = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(
                color=values,
                colorscale=[[0, "#E7EFF3"], [1, color]],
                line=dict(width=0),
            ),
            hovertemplate="%{y}: %{x:.1%}<extra></extra>",
            text=[f"{value:.1%}" for value in values],
            textposition="outside",
        )
    )
    figure.update_layout(
        title=dict(text=title, x=0.02, font=dict(size=14)),
        margin=dict(l=10, r=45, t=45, b=20),
        height=260,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(range=[0, 1], tickformat=".0%", gridcolor="#E7EDF2"),
        yaxis=dict(autorange="reversed", tickfont=dict(size=11)),
        font=dict(color=NAVY),
        showlegend=False,
    )
    st.plotly_chart(figure, use_container_width=True)


def shared_probability_chart(cbm: dict[str, float], auditor: dict[str, float]) -> None:
    labels = ["BCC", "Nevus", "Melanoma"]
    cbm_values = [float(cbm[label]) for label in labels]
    auditor_values = [float(auditor[label]) for label in labels]
    figure = go.Figure(
        [
            go.Bar(name="CBM conditional", x=labels, y=cbm_values, marker_color=TEAL),
            go.Bar(name="Auditor conditional", x=labels, y=auditor_values, marker_color=VIOLET),
        ]
    )
    figure.update_layout(
        barmode="group",
        title="Restricted shared-class comparison",
        height=300,
        margin=dict(l=20, r=20, t=45, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(range=[0, 1], tickformat=".0%", gridcolor="#E7EDF2"),
        legend=dict(orientation="h", y=1.08),
        font=dict(color=NAVY),
    )
    st.plotly_chart(figure, use_container_width=True)
    st.caption(
        "Conditional probabilities renormalized over BCC, Nevus/NV, and Melanoma/MEL. "
        "Other classes are excluded; these are not the complete model distributions "
        "or overall diagnostic confidence."
    )
