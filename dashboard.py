"""NERV — Cricket Performance Intelligence dashboard:  streamlit run dashboard.py
Reads the pipeline's parquet outputs through DuckDB. Filters re-rate players on the filtered evidence
using the same engine as the pipeline (league expectations and pressure thresholds stay fixed)."""
import os
from pathlib import Path
import duckdb
import pandas as pd
import streamlit as st
from pressureiq.config import Config, ROOT
from pressureiq.evaluate import prepare_rows, aggregate_side
from pressureiq import report as rp

st.set_page_config(page_title="NERV — Cricket Performance Intelligence", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        color: #eef2e7;
        background-color: #081212;
        background-image:
            linear-gradient(rgba(99, 138, 116, .035) 1px, transparent 1px),
            linear-gradient(90deg, rgba(99, 138, 116, .035) 1px, transparent 1px);
        background-size: 36px 36px;
    }
    [data-testid="stHeader"] {
        background: rgba(8, 18, 18, .92);
    }
    [data-testid="stMainBlockContainer"] {
        max-width: 1480px;
        padding-top: 2rem;
    }
    [data-testid="stSidebar"] {
        background: #0b1918;
        border-right: 1px solid #203a32;
    }
    h1, h2, h3, label, p {
        color: #eef2e7;
    }
    [data-testid="stMetric"] {
        padding: 16px 18px;
        border: 1px solid #28483c;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(31, 69, 57, .86), rgba(15, 39, 35, .9));
    }
    [data-testid="stMetricLabel"] {
        color: #b8c9ba;
    }
    [data-testid="stMetricValue"] {
        color: #d7f477;
    }
    [data-testid="stTabs"] button[role="tab"] {
        color: #b8c9ba;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #d7f477;
        border-bottom-color: #d7f477;
    }
    [data-testid="stBaseButton-primary"], [data-testid="stDownloadButton"] button {
        border-color: #d7f477;
        background: #d7f477;
        color: #11180d !important;
        font-weight: 700;
    }
    [data-testid="stDownloadButton"] button * {
        color: #11180d !important;
    }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid #28483c;
        border-radius: 12px;
        overflow: hidden;
    }
    .nerv-hero {
        position: relative;
        display: grid;
        grid-template-columns: minmax(0, 1.2fr) minmax(260px, .8fr);
        align-items: center;
        gap: 24px;
        min-height: 264px;
        margin: 4px 0 24px;
        padding: 24px 34px;
        overflow: hidden;
        border: 1px solid #2b4d40;
        border-radius: 20px;
        background:
            radial-gradient(ellipse at 82% 50%, rgba(87, 136, 74, .19), transparent 36%),
            linear-gradient(rgba(99, 138, 116, .045) 1px, transparent 1px),
            linear-gradient(90deg, rgba(99, 138, 116, .045) 1px, transparent 1px),
            linear-gradient(115deg, #10211e, #0b1918 72%);
        background-size: auto, 32px 32px, 32px 32px, auto;
    }
    .nerv-hero-copy {
        position: relative;
        z-index: 1;
    }
    .nerv-eyebrow {
        margin: 0 0 8px;
        color: #d7f477;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 3px;
    }
    .nerv-wordmark {
        margin: 0;
        color: #f1f3e9;
        font-size: clamp(56px, 7vw, 82px);
        font-weight: 900;
        letter-spacing: -4px;
        line-height: .95;
    }
    .nerv-tagline {
        margin: 8px 0 18px;
        color: #91b9ca;
        font-size: 13px;
        letter-spacing: .6px;
    }
    .nerv-score-tag {
        display: inline-block;
        padding: 9px 13px;
        border: 1px solid rgba(215, 244, 119, .6);
        border-radius: 8px;
        background: #d7f477;
        color: #11180d;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: .5px;
    }
    .nerv-context {
        margin: 17px 0 0;
        color: #b8c9ba;
        font-size: 9px;
        letter-spacing: 1px;
    }
    .nerv-hero-graphic {
        width: 100%;
        max-width: 370px;
        justify-self: center;
    }
    .nerv-hero-graphic svg {
        display: block;
        width: 100%;
        height: auto;
    }
    @media (max-width: 760px) {
        [data-testid="stMainBlockContainer"] {
            padding: 1rem 1rem 2rem;
        }
        .nerv-hero {
            grid-template-columns: 1fr;
            gap: 12px;
            padding: 24px;
        }
        .nerv-hero-graphic {
            width: min(100%, 300px);
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

cfg = Config()

base = Path(os.environ.get("PRESSUREIQ_DATA", ROOT / "data"))
proc, out = base / "processed", base / "outputs"
show_demo_warning = False
if not (proc / "states.parquet").exists() and (ROOT / "data/demo/processed/states.parquet").exists():
    base = ROOT / "data/demo"
    proc, out = base / "processed", base / "outputs"
    show_demo_warning = True
if not (proc / "states.parquet").exists():
    st.error("No pipeline outputs found. Run:  python -m pressureiq.pipeline")
    st.stop()


@st.cache_data(show_spinner="Loading states ...")
def load_states():
    con = duckdb.connect()
    return con.execute(f"select * from read_parquet('{(proc / 'states.parquet').as_posix()}')").df()


@st.cache_data(show_spinner="Scoring deliveries ...")
def prepared(side, q):
    return prepare_rows(load_states(), side, cfg, q=q)


states = load_states()
st.markdown(
    """
    <section class="nerv-hero">
        <div class="nerv-hero-copy">
            <p class="nerv-eyebrow">CRICKET PERFORMANCE INTELLIGENCE</p>
            <h1 class="nerv-wordmark">NERV</h1>
            <p class="nerv-tagline">MEASURE PERFORMANCE WHEN IT MATTERS</p>
            <span class="nerv-score-tag">PRESSUREIQ · VOE SCORE</span>
            <p class="nerv-context">BALL-BY-BALL / MATCH STATE / PLAYER VALUE</p>
        </div>
        <div class="nerv-hero-graphic">
            <svg viewBox="0 0 340 220" role="img" aria-label="Illustration of pressure and player value">
                <circle cx="170" cy="106" r="91" fill="none" stroke="#54754a" stroke-width="1" opacity=".7"/>
                <circle cx="170" cy="106" r="64" fill="none" stroke="#54754a" stroke-width="1" opacity=".4"/>
                <path d="M79 106h182M170 15v182" stroke="#82945c" stroke-width="1" opacity=".35"/>
                <rect x="153" y="77" width="34" height="58" rx="2" fill="#234439" stroke="#a9c27b" opacity=".8"/>
                <path d="M159 83v10m7-10v10m7-10v10m-14 37v10m7-10v10m7-10v10" stroke="#d4e4b2" stroke-width="1.3"/>
                <polyline points="39,167 88,141 126,153 164,99 202,120 246,55 292,75" fill="none" stroke="#8ce2a4" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
                <g fill="#e1fa6e">
                    <circle cx="39" cy="167" r="5"/>
                    <circle cx="88" cy="141" r="5"/>
                    <circle cx="126" cy="153" r="5"/>
                    <circle cx="164" cy="99" r="5"/>
                    <circle cx="202" cy="120" r="5"/>
                    <circle cx="246" cy="55" r="5"/>
                    <circle cx="292" cy="75" r="5"/>
                </g>
            </svg>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)
if show_demo_warning:
    st.warning("Showing SYNTHETIC demo data (data/demo). Run the pipeline on data/raw for real results.")


def style_chart(fig):
    colors = ["#d7f477", "#71d7a5", "#78bdd7", "#e7bb67", "#b2a1e5"]
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(12,26,24,.82)",
        font={"family": "Arial, sans-serif", "color": "#e8eee2"},
        colorway=colors,
        margin={"l": 24, "r": 18, "t": 58, "b": 24},
    )
    for index, trace in enumerate(fig.data):
        if hasattr(trace, "marker"):
            trace.marker.color = colors[index % len(colors)]
            trace.marker.line.color = "#10211e"
            trace.marker.line.width = 0.6
    fig.update_xaxes(gridcolor="#29423a", zerolinecolor="#456052", linecolor="#456052")
    fig.update_yaxes(gridcolor="#29423a", zerolinecolor="#456052", linecolor="#456052")
    return fig


c = st.columns(4)
c[0].metric("Matches analysed", f"{states.match_id.nunique():,}")
c[1].metric("Deliveries", f"{len(states):,}")
c[2].metric("Formats", ", ".join(sorted(states.format.unique())))
c[3].metric("Seasons", f"{states.season.min()}-{states.season.max()}")

with st.sidebar:
    side = st.radio("Role", ["bat", "bowl"], format_func=lambda s: "Batters" if s == "bat" else "Bowlers")
    q = st.slider("Pressure threshold (top share of deliveries)", 0.50, 0.95, cfg.pressure_q, 0.05,
                  help="0.75 = the top 25% of a format's pressure scores count as high pressure")
    fmts = st.multiselect("Format", sorted(states.format.unique()))
    seasons = st.multiselect("Season", sorted(states.season.unique()))
    tcol = "batting_team" if side == "bat" else "bowling_team"
    teams = st.multiselect("Team", sorted(t for t in states[tcol].dropna().unique() if t)) if tcol in states else []
    min_balls = st.number_input("Min pressure balls", 10, 1000, cfg.min_pressure_balls, 10)
cfg.min_pressure_balls = int(min_balls)

rows = prepared(side, q)
res = aggregate_side(rows, side, cfg, {"format": fmts, "season": seasons, "team": teams})
R = res["ratings"]
if R.empty:
    st.error("No player data is available for the selected dataset and filters.")
    st.stop()
grp = st.sidebar.selectbox("Rating population", sorted(R.group.unique(), key=lambda g: (g != "ALL", g)))
tab1, tab2, tab3 = st.tabs(["Rankings", "Player deep dive", "Model diagnostics"])

with tab1:
    r = R[(R.group == grp) & R.rating.notna()].sort_values("rating", ascending=False)
    st.caption(f"{len(r)} eligible players. 50 = average; bars show approximate 90% intervals.")
    st.plotly_chart(style_chart(rp.fig_rank_bars(r, "Pressure rating")), width="stretch")
    show = ["rank", "player", "rating", "rating_lo", "rating_hi", "confidence_tier", "p_n", "p_matches",
            "contrib_abs", "contrib_res", "contrib_cons"]
    show += ["sr_p", "delta_sr_adj", "wkt_per100_p"] if side == "bat" else ["econ_p", "delta_econ_adj", "wkt_per100_p"]
    st.dataframe(r[show].round(2), width="stretch", hide_index=True)
    st.download_button("Download CSV", r.to_csv(index=False), f"nerv_{side}_{grp}.csv")

with tab2:
    players = sorted(R.player.unique())
    p = st.selectbox("Player", players)
    pr = R[(R.player == p)]
    st.dataframe(pr.dropna(axis=1, how="all").round(2).T.astype(str) if len(pr) else pr, width="stretch")
    row = pr[pr.group == grp]
    if len(row) and row.iloc[0].n_p > 0 and row.iloc[0].n_q > 0:
        a, b = st.columns(2)
        a.plotly_chart(style_chart(rp.fig_pressure_vs_normal(row.iloc[0], side)), width="stretch")
        b.plotly_chart(style_chart(rp.fig_phase(res["phase"], p)), width="stretch")
    st.plotly_chart(style_chart(rp.fig_consistency(res["player_match"], p)), width="stretch")
    if len(pr[pr.group != "ALL"]) > 1:
        st.subheader("Format comparison")
        st.dataframe(pr[pr.group != "ALL"][["group", "rating", "p_n", "abs_adj", "res_adj", "confidence_tier"]].round(2), hide_index=True)

with tab3:
    a, b = st.columns(2)
    a.plotly_chart(style_chart(rp.fig_pressure_distribution(states, side)), width="stretch")
    b.plotly_chart(style_chart(rp.fig_components(states)), width="stretch")
    sp = out / "sensitivity.csv"
    if sp.exists():
        st.plotly_chart(style_chart(rp.fig_sensitivity(pd.read_csv(sp))), width="stretch")
        st.dataframe(pd.read_csv(sp).round(3), hide_index=True)
    dqp = out / "data_quality.csv"
    if dqp.exists():
        st.subheader("Data-quality warnings")
        st.dataframe(pd.read_csv(dqp), hide_index=True, width="stretch")
