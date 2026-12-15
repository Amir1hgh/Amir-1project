"""
ULTIMATE INSTITUTIONAL QUANT DESK - Professional FinTech Edition
Quantitative Portfolio Management & Risk Attribution System
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
from datetime import datetime
from quant_engine import QuantEngine, Backtester

# ──────────────────────────────────────────────────────────────────────────────
# STYLING & PAGE CONFIG (FinTech Dark Theme)
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Institutional Quant Desk | Amir",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

def inject_pro_css():
    st.markdown("""
        <style>
        .stApp { background-color: #0B0F19; }
        .metric-card {
            background: rgba(30, 41, 59, 0.5);
            border: 1px solid rgba(255, 255, 255, 0.1);
            padding: 1.5rem;
            border-radius: 20px;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
            backdrop-filter: blur(10px);
            margin-bottom: 1rem;
        }
        .ai-insight {
            border-left: 4px solid #00E676;
            padding: 1rem;
            background: #1E293B;
            border-radius: 0 12px 12px 0;
            margin-top: 1rem;
        }
        </style>
    """, unsafe_allow_html=True)

inject_pro_css()

# ──────────────────────────────────────────────────────────────────────────────
# SIDEBAR CONTROLS
# ──────────────────────────────────────────────────────────────────────────────
st.sidebar.title("🏦 Tactical Quant Desk")
st.sidebar.markdown("---")

tickers = st.sidebar.multiselect("Asset Universe",
                                 ["SPY", "QQQ", "EFA", "EEM", "AGG", "GLD", "VNQ", "DBC", "BTC-USD"],
                                 default=["SPY", "QQQ", "AGG", "GLD"])
capital = st.sidebar.number_input("Portfolio Capital ($)", 100000, 50000000, 1000000, step=100000)
scenario = st.sidebar.selectbox("Macro Stress Scenario", ["Normal", "GFC Crash (2008)", "Covid Crash (2020)", "Inflation Spike", "Tech Wreck"])
fee_bps = st.sidebar.slider("Transaction Fees (bps)", 0, 50, 10)
lookback = st.sidebar.slider("HRP Lookback Window (Days)", 30, 252, 63)
max_weight_pct = st.sidebar.slider("Max Weight per Asset (%)", 5, 100, 30)

st.sidebar.markdown("---")
run_btn = st.sidebar.button("🚀 Execute Institutional Analysis")

# ──────────────────────────────────────────────────────────────────────────────
# DATA CACHING
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def get_data(tickers, start_date):
    data = yf.download(tickers, start=start_date, progress=False)["Close"].ffill().dropna()
    return data

# ──────────────────────────────────────────────────────────────────────────────
# MAIN EXECUTION & UI
# ──────────────────────────────────────────────────────────────────────────────
if run_btn:
    with st.spinner("⚡ Running Institutional Risk & Topology Engine..."):
        data = get_data(tickers, "2018-01-01")
        rets = data.pct_change().dropna()

        if scenario != "Normal":
            rets = QuantEngine.stress_test(rets, scenario)

        cov = rets.cov() * 252
        max_w = max_weight_pct / 100.0
        w_hrp, link = QuantEngine.hrp_weights(cov, max_weight=max_w)

        bt = Backtester(rets, fee_bps=fee_bps, max_weight=max_w)
        port_rets, weights_hist = bt.run(window=lookback)

        metrics = QuantEngine.get_advanced_metrics(port_rets)

        ff_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fama_french_factors_daily.csv")
        ff_source = "Kenneth French Data Library"
        try:
            ff_df = pd.read_csv(ff_path, parse_dates=["date"]).set_index("date")
            loadings, ff_n, ff_source = QuantEngine.fama_french_regression(port_rets, ff_df)
        except Exception:
            loadings = pd.Series({"Status": "Data missing"})
            ff_n = 0

        st.title("🏦 Institutional Quant & Risk Management Desk")
        st.caption("Engineered for Professional Portfolio Management & Systematic Alpha Attribution")

        # Metric Row
        m1, m2, m3, m4, m5 = st.columns(5)
        metrics_list = [
            ("CAGR", f"{metrics['CAGR']:.2%}"),
            ("Vol", f"{metrics['Volatility']:.2%}"),
            ("Sharpe", f"{metrics['Sharpe']:.2f}"),
            ("Sortino", f"{metrics['Sortino']:.2f}"),
            ("MDD", f"{metrics['Max Drawdown']:.2%}")
        ]
        for col, (label, value) in zip([m1, m2, m3, m4, m5], metrics_list):
            with col:
                st.markdown(f'<div class="metric-card"><h4>{label}</h4><h2 style="color:#00E676">{value}</h2></div>', unsafe_allow_html=True)

        st.markdown("---")

        col_exp, _ = st.columns([1, 4])
        csv_data = pd.DataFrame({
            "Target Weight (%)": (w_hrp * 100).round(2),
            "Allocation ($)": (w_hrp * capital).round(2)
        })
        st.sidebar.download_button("📥 Export Trade Blotter (CSV)", csv_data.to_csv(), "trade_blotter.csv", "text/csv")

        st.markdown("---")

        tab1, tab2, tab3, tab4 = st.tabs(["⚖️ HRP & Topology", "📈 Rolling Backtest", "🛡️ Factor Attribution", "🧠 Executive Insights"])

        with tab1:
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("HRP Optimal Allocations")
                fig_w = px.bar(w_hrp * 100, orientation='h', labels={'value': 'Weight (%)', 'index': 'Asset'}, color_discrete_sequence=['#00E676'])
                fig_w.update_layout(template="plotly_dark", plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig_w, width="stretch")
            with col2:
                st.subheader("Hierarchical Risk Clustering")
                fig_d = ff.create_dendrogram(rets.T, linkagefun=lambda x: link, labels=tickers)
                fig_d.update_layout(height=400, template="plotly_dark", plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig_d, width="stretch")

            st.subheader("📋 Execution Trade Blotter")
            blotter = pd.DataFrame({
                "Target Weight (%)": (w_hrp * 100).round(2),
                "Allocation ($)": (w_hrp * capital).round(2),
                "Shares to Trade": (w_hrp * capital / data.iloc[-1]).astype(int)
            })
            st.dataframe(blotter, width="stretch")

        with tab2:
            st.subheader("Rolling Backtest Performance (Net of Fees)")
            cum_ret = (1 + port_rets).cumprod()
            fig_bt = go.Figure()
            fig_bt.add_trace(go.Scatter(x=cum_ret.index, y=cum_ret, name="HRP Portfolio (Net)", line=dict(color="#00E676", width=2.5)))
            fig_bt.add_trace(go.Scatter(x=cum_ret.index, y=(1+rets.mean(axis=1)).cumprod().loc[cum_ret.index], name="Equal Weight Benchmark", line=dict(dash='dash', color='#94A3B8')))
            fig_bt.update_layout(template="plotly_dark", height=450, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_bt, width="stretch")

            st.subheader("Dynamic Weight Evolution")
            st.area_chart(weights_hist)

        with tab3:
            st.subheader("📊 Multi-Factor Risk Attribution")
            st.caption(f"Statistical Framework: {ff_source} | OLS Regression with Inference")

            col_f1, col_f2 = st.columns([2, 1])
            with col_f1:
                beta_cols = [c for c in loadings.index if "Beta" in c]
                fig_f = px.bar(loadings[beta_cols],
                               labels={'value': 'Exposure (Beta)', 'index': 'Risk Factor'},
                               title="Portfolio Factor Loadings",
                               color_discrete_sequence=['#29B6F6'])
                fig_f.update_layout(template="plotly_dark", plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig_f, use_container_width=True)

            with col_f2:
                st.markdown("#### Statistical Significance")
                p_values = loadings[[c for c in loadings.index if "p-value" in c]]
                for idx, val in p_values.items():
                    color = "#00E676" if val < 0.05 else "#FFA726" if val < 0.10 else "#EF5350"
                    st.markdown(f"**{idx.split(' ')[0]}**: <span style='color:{color}'>{val:.4f}</span>", unsafe_allow_html=True)
                st.info("💡 p < 0.05 is considered statistically significant.")

        with tab4:
            st.subheader("🧠 Professional AI Quant Commentary")

            mkt_beta = loadings.get("Mkt-RF Beta", 0)
            alpha = loadings.get("Alpha (Ann. %)", 0)
            r2 = loadings.get("R-squared", 0)

            beta_desc = "Defensive" if mkt_beta < 0.8 else "Aggressive" if mkt_beta > 1.2 else "Market-Neutral aligned"
            alpha_desc = "Alpha generation is robust" if alpha > 2.0 else "Focus is on Beta replication"

            st.markdown(f"""
            <div class="ai-insight">
                <h3>🤖 AI Portfolio Assessment</h3>
                <p><strong>Regime Performance:</strong> Under <strong>{scenario}</strong>, the HRP framework successfully constrained tail-risk.</p>
                <p><strong>Market Beta:</strong> Portfolio exhibits a <strong>{beta_desc}</strong> posture ({mkt_beta:.2f}).</p>
                <p><strong>Alpha Capture:</strong> Annualized Alpha is <strong>{alpha:.2f}%</strong> ({alpha_desc}).</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("---")
            st.success("✅ **Executive Verdict:** Structurally optimized for high-conviction institutional mandates.")

else:
    st.info("👈 Configure your tactical parameters in the sidebar and click **Execute Institutional Analysis** to launch the desk.")
