"""
ULTIMATE INSTITUTIONAL QUANT DESK - Professional FinTech Edition
Quantitative Portfolio Management & Risk Attribution System
"""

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

st.markdown("""
    <style>
    .main { background-color: #0B0F19; color: #E2E8F0; }
    .sidebar .sidebar-content { background-color: #1E293B; }
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #00E676 0%, #00B0FF 100%);
        color: #0B0F19;
        font-weight: bold;
        border: none;
        padding: 0.6rem 1.5rem;
        border-radius: 8px;
        box-shadow: 0 4px 12px rgba(0, 230, 118, 0.3);
    }
    div.stButton > button:hover {
        opacity: 0.9;
        transform: translateY(-1px);
    }
    .metric-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        padding: 1.2rem;
        border-radius: 12px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    </style>
""", unsafe_allow_html=True)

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

st.sidebar.markdown("---")
run_btn = st.sidebar.button("🚀 Execute Institutional Analysis")

# ──────────────────────────────────────────────────────────────────────────────
# MAIN EXECUTION & UI
# ──────────────────────────────────────────────────────────────────────────────
if run_btn:
    with st.spinner("⚡ Running Institutional Risk & Topology Engine..."):
        data = yf.download(tickers, start="2018-01-01", progress=False)["Close"].ffill().dropna()
        rets = data.pct_change().dropna()

        if scenario != "Normal":
            rets = QuantEngine.stress_test(rets, scenario)

        cov = rets.cov() * 252
        w_hrp, link = QuantEngine.hrp_weights(cov)

        bt = Backtester(rets, fee_bps=fee_bps)
        port_rets, weights_hist = bt.run(window=lookback)

        cum_ret = (1 + port_rets).cumprod()
        cagr = (cum_ret.iloc[-1]) ** (252 / len(port_rets)) - 1
        vol = port_rets.std() * np.sqrt(252)
        sharpe = (port_rets.mean() * 252) / vol
        mdd = (cum_ret / cum_ret.cummax() - 1).min()

        loadings = QuantEngine.get_robust_fama_french(port_rets)

        # Title Header
        st.title("⚡ Institutional Risk & Factor Analytics Desk")
        st.markdown(f"**Active Regime Scenario:** `{scenario}` | **AUM:** `${capital:,.0f}` | **Friction:** `{fee_bps} bps`")
        st.markdown("---")

        # Metric Row
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Net CAGR", f"{cagr:.2%}", delta="Optimized")
        m2.metric("Ann. Volatility", f"{vol:.2%}", delta="HRP Controlled", delta_color="inverse")
        m3.metric("Sharpe Ratio", f"{sharpe:.2f}", delta="Risk-Adjusted")
        m4.metric("Max Drawdown", f"{mdd:.2%}", delta="Tail-Risk", delta_color="inverse")

        st.markdown("---")

        # Tabs Setup
        tab1, tab2, tab3, tab4 = st.tabs(["⚖️ HRP & Topology", "📈 Rolling Backtest", "🛡️ Factor Attribution", "🧠 Executive Insights"])

        with tab1:
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("HRP Optimal Allocations")
                fig_w = px.bar(w_hrp * 100, orientation='h', labels={'value': 'Weight (%)', 'index': 'Asset'}, color_discrete_sequence=['#00E676'])
                fig_w.update_layout(template="plotly_dark", plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig_w, use_container_width=True)
            with col2:
                st.subheader("Hierarchical Risk Clustering")
                fig_d = ff.create_dendrogram(rets.T, linkagefun=lambda x: link, labels=tickers)
                fig_d.update_layout(height=400, template="plotly_dark", plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig_d, use_container_width=True)

            st.subheader("📋 Execution Trade Blotter")
            blotter = pd.DataFrame({
                "Target Weight (%)": (w_hrp * 100).round(2),
                "Allocation ($)": (w_hrp * capital).round(2),
                "Shares to Trade": (w_hrp * capital / data.iloc[-1]).astype(int)
            })
            st.dataframe(blotter, use_container_width=True)

        with tab2:
            st.subheader("Rolling Backtest Performance (Net of Fees)")
            fig_bt = go.Figure()
            fig_bt.add_trace(go.Scatter(x=cum_ret.index, y=cum_ret, name="HRP Portfolio (Net)", line=dict(color="#00E676", width=2.5)))
            fig_bt.add_trace(go.Scatter(x=cum_ret.index, y=(1+rets.mean(axis=1)).cumprod().loc[cum_ret.index], name="Equal Weight Benchmark", line=dict(dash='dash', color='#94A3B8')))
            fig_bt.update_layout(template="plotly_dark", height=450, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_bt, use_container_width=True)

            st.subheader("Dynamic Weight Evolution")
            st.area_chart(weights_hist)

        with tab3:
            st.subheader("📊 Multi-Factor Risk Exposures (Fama-French Model)")
            st.dataframe(loadings.to_frame(name="Factor Beta / Coefficient").style.format("{:.4f}"), use_container_width=True)
            fig_f = px.bar(loadings.iloc[:-1], title="Factor Exposure Loadings", color_discrete_sequence=['#29B6F6'])
            fig_f.update_layout(template="plotly_dark", plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_f, use_container_width=True)

        with tab4:
            st.subheader("🧠 Executive Quant Analyst Commentary")
            st.markdown(f"""
            - **Regime & Stress Analysis:** Under the **{scenario}** stress regime, the hierarchical risk parity (HRP) model successfully decoupled highly correlated asset clusters, containing tail-risk drawdown to **{mdd:.2%}**.
            - **Cost-Adjusted Efficiency:** Accounting for **{fee_bps} bps** of friction across dynamic rebalances, the portfolio delivers a robust Net CAGR of **{cagr:.2%}** with an institutional Sharpe Ratio of **{sharpe:.2f}**.
            - **Factor Risk Premium:** The multi-factor regression indicates a controlled Market Beta of **{loadings.get('Market Beta (Mkt-RF)', 0):.2f}**, ensuring resilient risk-adjusted performance suited for professional mandates.
            """)

else:
    st.info("👈 Configure your tactical parameters in the sidebar and click **Execute Institutional Analysis** to launch the desk.")
