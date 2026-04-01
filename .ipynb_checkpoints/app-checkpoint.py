import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from analysis import run_analysis, calculate_wacc
import yfinance as yf

# ── PAGE CONFIG ───────────────────────────────────────────
st.set_page_config(
    page_title  = "Investment Analysis Tool",
    # page_icon   = "",
    layout      = "wide",
    initial_sidebar_state = "expanded"
)

# ── CUSTOM CSS ────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .main { background-color: #F7F8FA; }
    
    /* Metric cards */
    [data-testid="metric-container"] {
        background-color: white;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 16px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }
    
    /* Sidebar background only */
    [data-testid="stSidebar"] {
        background-color: #1B2B4B;
    }

    /* Sidebar text - only labels and markdown */
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stMarkdown h1,
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span {
        color: white !important;
    }

    /* Expander border only */
    [data-testid="stSidebar"] [data-testid="stExpander"] {
        border: 1px solid rgba(255,255,255,0.3) !important;
        border-radius: 4px !important;
    }

    /* Expander header text */
    [data-testid="stSidebar"] [data-testid="stExpander"] summary span {
        color: white !important;
    }

    /* Expander content background */
    [data-testid="stSidebar"] details {
        background-color: #1B2B4B !important;
    }
    
    [data-testid="stSidebar"] details > div {
        background-color: #1B2B4B !important;
    }

    [data-testid="stSidebar"] details[open] {
        background-color: #1B2B4B !important;
    }

    [data-testid="stSidebar"] details[open] > div {
        background-color: #1B2B4B !important;
    }

    /* Sidebar input boxes - dark text on light background */
    [data-testid="stSidebar"] input {
        color: #1B2B4B !important;
        background-color: white !important;
    }

    /* Slider all text elements */
    [data-testid="stSidebar"] .stSlider * {
        color: white !important;
    }
    /* Slider green track and dot */
    [data-testid="stSidebar"] [data-testid="stSlider"] > div > div > div {
        background-color: #C4A882 !important;
    }
    [data-testid="stSidebar"] [data-testid="stSlider"] div[role="slider"] {
        background-color: #C4A882 !important;
        border: 2px solid white !important;
    }
    
    /* Headers */
    h1 { color: #1B2B4B; font-family: 'Georgia', serif; }
    h2 { color: #1B2B4B; }
    h3 { color: #1B2B4B; }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        display: flex;
        justify-content: space-between;
        gap: 0px;
        background-color: white;
        border-radius: 4px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        flex: 1;
        text-align: center;
        border-radius: 4px !important;
        color: #888888 !important;
        font-weight: 500;
        padding: 8px 0px !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: #f0f4f8 !important;
        color: #1B2B4B !important;
        border-radius: 4px !important;
        border-bottom: 0px solid #1B2B4B !important;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #F7F8FA !important;
        color: #1B2B4B !important;
    }

    /* Button */
    .stButton > button {
        background-color: #C4A882 !important;
        color: white !important;
        border-radius: 8px;
        border: none;
        padding: 12px;
        font-weight: 600;
        width: 100%;
    }
    .stButton > button:hover {
        background-color: #b09060 !important;
    }

    /* Divider */
    hr { border-color: #e0e0e0; }

    /* Summary metrics font */
    [data-testid="metric-container"] label {
        font-size: 10px !important;
        font-family: 'Georgia', serif !important;
        color: #888888 !important;
        letter-spacing: 0.5px !important;
        text-transform: uppercase !important;
    }

    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        font-size: 14px !important;
        font-family: 'Georgia', serif !important;
        color: #1B2B4B !important;
        font-weight: 600 !important;
    }

    [data-testid="metric-container"] div[data-testid="stMetricValue"] > div {
        font-size: 14px !important;
    }

</style>
""", unsafe_allow_html=True)

# ── CACHED FUNCTIONS ──────────────────────────────────────
@st.cache_data(show_spinner=False)
def get_auto_wacc(ticker):
    stock       = yf.Ticker(ticker)
    info        = stock.info
    IS          = stock.financials.T / 1e6
    BS          = stock.balance_sheet.T / 1e6
    IS.index    = pd.to_datetime(IS.index).year
    BS.index    = pd.to_datetime(BS.index).year
    return calculate_wacc(stock, IS, BS, info)["wacc"]

@st.cache_data(show_spinner=False)
def get_company_info(ticker):
    stock   = yf.Ticker(ticker)
    info    = stock.info
    hist    = stock.history(period="5y")
    return info, hist

# ── SIDEBAR ───────────────────────────────────────────────
st.sidebar.markdown("##  Investment Analysis")
st.sidebar.markdown("---")
st.sidebar.markdown("### Company Details")

ticker          = st.sidebar.text_input("Ticker Symbol", "RACE").upper()
company_name    = st.sidebar.text_input("Company Name", "Ferrari N.V.")
peers_input     = st.sidebar.text_input("Peer Tickers (comma separated)", "TM, BMWYY, VWAGY")
peers           = [p.strip() for p in peers_input.split(",")]

auto_wacc       = get_auto_wacc(ticker)
auto_wacc_pct   = int(round(auto_wacc * 100))

with st.sidebar.expander("DCF Assumptions"):
    discount_rate           = st.slider("WACC %",                   5, 20, auto_wacc_pct, 1) / 100
    terminal_growth_rate    = st.slider("Terminal Growth Rate %",    1, 5,  2, 1) / 100
    ebitda_margin_target    = st.slider("Target EBITDA Margin %",    5, 50, 25, 1) / 100
    capex_pct_revenue       = st.slider("CapEx as % of Revenue",     1, 20, 5, 1) / 100
    nwc_pct_revenue         = st.slider("Net Working Capital %",     1, 10, 3, 1) / 100

with st.sidebar.expander("Revenue Growth Rates"):
    g1 = st.slider("Year 1 %", 0, 30, 8, 1) / 100
    g2 = st.slider("Year 2 %", 0, 30, 7, 1) / 100
    g3 = st.slider("Year 3 %", 0, 30, 6, 1) / 100
    g4 = st.slider("Year 4 %", 0, 30, 5, 1) / 100
    g5 = st.slider("Year 5 %", 0, 30, 5, 1) / 100

revenue_growth_rates = [g1, g2, g3, g4, g5]

st.sidebar.markdown("---")
run = st.sidebar.button(" Run Analysis")

# ── HEADER ────────────────────────────────────────────────
col_logo, col_title = st.columns([1, 6])

with col_logo:
    try:
        info, hist  = get_company_info(ticker)
        logo_url    = info.get("logo_url", "")
        if logo_url:
            st.image(logo_url, width=80)
    except:
        pass

with col_title:
    st.markdown(f"# 📊 {company_name}")
    try:
        sector      = info.get("sector", "")
        industry    = info.get("industry", "")
        exchange    = info.get("exchange", "")
        st.markdown(f"**{exchange}:{ticker}** &nbsp;|&nbsp; {sector} &nbsp;|&nbsp; {industry}")
    except:
        st.markdown(f"**{ticker}**")

st.markdown("---")

# ── SUMMARY METRICS + PRICE CHART ────────────────────────
try:
    info, hist  = get_company_info(ticker)
    currency    = info.get("currency", "USD")

    col_metrics, col_chart = st.columns([1, 2])

    with col_metrics:
        st.markdown("#### Key Metrics")
        m1, m2 = st.columns(2)
        m1.metric("Price",          f"{currency} {info.get('currentPrice', 0):,.2f}")
        mktcap = info.get('marketCap', 0)
        m2.metric("Market Cap", f"{currency} {mktcap/1e12:,.1f}T" if mktcap > 1e12 else f"{currency} {mktcap/1e9:,.1f}B")
        m3, m4 = st.columns(2)
        ev = info.get('enterpriseValue', 0)
        m3.metric("EV", f"{currency} {ev/1e12:,.1f}T" if ev > 1e12 else f"{currency} {ev/1e9:,.1f}B")
        m4.metric("P/E (TTM)",      f"{info.get('trailingPE', 0):,.1f}x")
        m5, m6 = st.columns(2)
        m5.metric("EV/EBITDA",      f"{info.get('enterpriseToEbitda', 0):,.1f}x")
        m6.metric("52W High",       f"{currency} {info.get('fiftyTwoWeekHigh', 0):,.2f}")

    with col_chart:
        hist["MA50"]    = hist["Close"].rolling(50).mean()
        hist["MA200"]   = hist["Close"].rolling(200).mean()

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(hist.index, hist["Close"],  color="#2c7bb6",  linewidth=1.5, label="Price")
        ax.plot(hist.index, hist["MA50"],   color="#f39c12",  linewidth=1,   linestyle="--", label="50 Day MA")
        ax.plot(hist.index, hist["MA200"],  color="#e74c3c",  linewidth=1,   linestyle="--", label="200 Day MA")
        ax.fill_between(hist.index, hist["Close"], alpha=0.05, color="#2c7bb6")
        ax.set_title(f"{company_name} — 5 Year Price History",
                     fontsize=12, fontweight='bold', color="#1B2B4B")
        ax.set_ylabel(f"Price ({currency})")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.2)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)

except:
    pass

st.markdown("---")

# ── MAIN CONTENT ──────────────────────────────────────────
if run:
    if not ticker:
        st.error("❌ Please enter a ticker symbol")
        st.stop()
    if not company_name:
        st.error("❌ Please enter a company name")
        st.stop()
    if len(peers) == 0 or peers == [""]:
        st.error("❌ Please enter at least one peer ticker")
        st.stop()

    with st.spinner(f"Analysing {company_name} ({ticker})..."):
        try:
            results = run_analysis(
                ticker                  = ticker,
                company_name            = company_name,
                peers                   = peers,
                revenue_growth_rates    = revenue_growth_rates,
                ebitda_margin_target    = ebitda_margin_target,
                capex_pct_revenue       = capex_pct_revenue,
                nwc_pct_revenue         = nwc_pct_revenue,
                terminal_growth_rate    = terminal_growth_rate,
                discount_rate           = discount_rate,
            )

            if results is None:
                st.error("❌ Analysis failed — check your ticker and try again")
                st.stop()

            # ── RECOMMENDATION BANNER ─────────────────────
            rec     = results["recommendation"]
            upside  = results["upside"]
            iv      = results["intrinsic_value_ps"]
            cp      = results["current_price"]
            scores  = results["scores"]
            total   = sum(scores.values())
            maximum = len(scores) * 3

            if rec == "BUY":
               st.success(f"BUY  |  Intrinsic Value: USD {iv:.2f}  |  Current Price: USD {cp:.2f}  |  Upside: {upside:+.1f}%  |  Score: {total}/{maximum}")

            elif rec == "HOLD":
                st.warning(f"HOLD  |  Intrinsic Value: USD {iv:.2f}  |  Current Price: USD {cp:.2f}  |  Upside: {upside:+.1f}%  |  Score: {total}/{maximum}")

            else:
                st.error(f"SELL  |  Intrinsic Value: USD {iv:.2f}  |  Current Price: USD {cp:.2f}  |  Upside: {upside:+.1f}%  |  Score: {total}/{maximum}")


            st.markdown("---")

            # ── SCORE GAUGE ───────────────────────────────
            score_pct   = total / maximum * 100
            fig, ax     = plt.subplots(figsize=(6, 3), subplot_kw=dict(polar=False))
            ax.set_xlim(0, 10)
            ax.set_ylim(0, 5)
            ax.axis('off')

            # Background arc sections
            for i, (label, color, start, end) in enumerate([
                ("SELL", "#e74c3c", 0, 3.3),
                ("HOLD", "#f39c12", 3.3, 6.6),
                ("BUY",  "#27ae60", 6.6, 10),
            ]):
                ax.barh(2, end - start, left=start, height=1.5,
                        color=color, alpha=0.3, edgecolor='white', linewidth=2)
                ax.text((start + end) / 2, 2, label,
                        ha='center', va='center', fontsize=11, fontweight='bold', color=color)

            # Score needle
            needle_pos = score_pct / 10
            ax.annotate('', xy=(needle_pos, 2.75), xytext=(needle_pos, 1.25),
                        arrowprops=dict(arrowstyle='->', color='#1B2B4B', lw=2.5))
            ax.text(needle_pos, 0.5, f"{score_pct:.0f}%",
                    ha='center', fontsize=13, fontweight='bold', color='#1B2B4B')

            fig.patch.set_facecolor('white')
            plt.tight_layout()

            col_gauge, col_scores = st.columns([2, 3])
            with col_gauge:
                st.subheader("Overall Score")
                st.pyplot(fig)

            with col_scores:
                st.subheader("Score Breakdown")
                for category, score in scores.items():
                    color = "🟢" if score == 3 else "🟡" if score == 2 else "🔴"
                    st.markdown(f"{color} **{category}** — {score}/3")

            st.markdown("---")

            # ── TABS ──────────────────────────────────────
            tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
                " Profitability",
                " Leverage",
                " Liquidity",
                " Operations",
                " FCF & Investment",
                " Valuation & DCF",
                " Comps"
            ])

            def clean_chart(ax):
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.grid(True, alpha=0.2)

            # ── TAB 1 PROFITABILITY ───────────────────────
            with tab1:
                st.subheader("Profitability Ratios")
                st.dataframe(results["profitability"].style\
                    .background_gradient(cmap="RdYlGn", axis=0)\
                    .format("{:.2f}"), use_container_width=True)

                fig, axes = plt.subplots(1, 2, figsize=(14, 4))
                years = results["profitability"].index.astype(str)
                for col, label in zip(["Gross Margin %", "EBITDA Margin %", "Net Margin %"],
                                      ["Gross", "EBITDA", "Net"]):
                    axes[0].plot(years, results["profitability"][col], marker='o', label=label, linewidth=2)
                axes[0].set_title("Margin Trends", fontweight='bold')
                axes[0].legend()
                clean_chart(axes[0])

                for col, label in zip(["ROE %", "ROA %", "ROIC %"], ["ROE", "ROA", "ROIC"]):
                    axes[1].plot(years, results["profitability"][col], marker='o', label=label, linewidth=2)
                axes[1].set_title("Return Metrics", fontweight='bold')
                axes[1].legend()
                clean_chart(axes[1])
                plt.tight_layout()
                st.pyplot(fig)

            # ── TAB 2 LEVERAGE ────────────────────────────
            with tab2:
                st.subheader("Leverage Ratios")
                st.dataframe(results["leverage"].style\
                    .background_gradient(cmap="RdYlGn_r", axis=0)\
                    .format("{:.2f}"), use_container_width=True)

                fig, axes = plt.subplots(1, 2, figsize=(14, 4))
                years = results["leverage"].index.astype(str)
                axes[0].bar(years, results["leverage"]["Debt to Equity"],
                            color="#1B2B4B", alpha=0.8)
                axes[0].set_title("Debt to Equity", fontweight='bold')
                clean_chart(axes[0])

                axes[1].plot(years, results["leverage"]["Interest Coverage (x)"],
                             marker='o', color="#1B2B4B", linewidth=2)
                axes[1].axhline(y=3, color='red', linestyle='--', label="3x minimum")
                axes[1].set_title("Interest Coverage", fontweight='bold')
                axes[1].legend()
                clean_chart(axes[1])
                plt.tight_layout()
                st.pyplot(fig)

            # ── TAB 3 LIQUIDITY ───────────────────────────
            with tab3:
                st.subheader("Liquidity Ratios")
                st.dataframe(results["liquidity"].style\
                    .background_gradient(cmap="RdYlGn", axis=0)\
                    .format("{:.2f}"), use_container_width=True)

                fig, axes = plt.subplots(1, 2, figsize=(14, 4))
                years = results["liquidity"].index.astype(str)
                for col, label in zip(["Current Ratio", "Quick Ratio", "Cash Ratio"],
                                      ["Current", "Quick", "Cash"]):
                    axes[0].plot(years, results["liquidity"][col],
                                 marker='o', label=label, linewidth=2)
                axes[0].axhline(y=1, color='red', linestyle='--', alpha=0.5)
                axes[0].set_title("Liquidity Ratios", fontweight='bold')
                axes[0].legend()
                clean_chart(axes[0])

                colors = ["#C4A882" if v > 0 else "#e74c3c"
                          for v in results["liquidity"]["Working Capital ($M)"]]
                axes[1].bar(years, results["liquidity"]["Working Capital ($M)"],
                            color=colors, alpha=0.85)
                axes[1].set_title("Working Capital ($M)", fontweight='bold')
                clean_chart(axes[1])
                plt.tight_layout()
                st.pyplot(fig)

            # ── TAB 4 OPERATIONS ──────────────────────────
            with tab4:
                st.subheader("Operational Efficiency")
                st.dataframe(results["operational"].style\
                    .background_gradient(cmap="RdYlGn", axis=0)\
                    .format("{:.2f}"), use_container_width=True)

                fig, axes = plt.subplots(1, 2, figsize=(14, 4))
                years = results["operational"].index.astype(str)
                for col, label in zip(["Days Sales Outstanding",
                                       "Days Inventory Outstanding",
                                       "Days Payable Outstanding"],
                                      ["DSO", "DIO", "DPO"]):
                    axes[0].plot(years, results["operational"][col],
                                 marker='o', label=label, linewidth=2)
                axes[0].set_title("DSO vs DIO vs DPO", fontweight='bold')
                axes[0].legend()
                clean_chart(axes[0])

                colors = ["#C4A882" if v < 30 else "#f39c12" if v < 60 else "#e74c3c"
                          for v in results["operational"]["Cash Conversion Cycle"]]
                axes[1].bar(years, results["operational"]["Cash Conversion Cycle"],
                            color=colors, alpha=0.85)
                axes[1].set_title("Cash Conversion Cycle (Days)", fontweight='bold')
                clean_chart(axes[1])
                plt.tight_layout()
                st.pyplot(fig)

            # ── TAB 5 FCF ─────────────────────────────────
            with tab5:
                st.subheader("FCF & Investment Analysis")
                st.dataframe(results["investment"].style\
                    .background_gradient(cmap="RdYlGn", axis=0)\
                    .format("{:.2f}"), use_container_width=True)

                fig, axes = plt.subplots(1, 2, figsize=(14, 4))
                years = results["investment"].index.astype(str)
                axes[0].fill_between(years, results["investment"]["FCF Margin %"],
                                     alpha=0.2, color="#C4A882")
                axes[0].plot(years, results["investment"]["FCF Margin %"],
                             marker='o', color="#C4A882", linewidth=2)
                axes[0].set_title("FCF Margin %", fontweight='bold')
                clean_chart(axes[0])

                colors = ["#C4A882" if v > 0 else "#e74c3c"
                          for v in results["investment"]["FCF Growth %"].fillna(0)]
                axes[1].bar(years, results["investment"]["FCF Growth %"].fillna(0),
                            color=colors, alpha=0.85)
                axes[1].set_title("FCF Growth % YoY", fontweight='bold')
                clean_chart(axes[1])
                plt.tight_layout()
                st.pyplot(fig)

            # ── TAB 6 VALUATION & DCF ─────────────────────
            with tab6:
                st.subheader("Valuation & DCF")

                col1, col2, col3 = st.columns(3)
                col1.metric("Intrinsic Value",  f"${results['intrinsic_value_ps']:.2f}")
                col2.metric("Market Price",    f"${results['current_price']:.2f}")
                col3.metric("Upside/Downside",  f"{results['upside']:+.1f}%")

                st.markdown("---")
                st.subheader("WACC Breakdown")
                wacc_data = results["wacc_data"]
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("WACC",             f"{wacc_data['wacc']:.2%}")
                col2.metric("Cost of Equity",   f"{wacc_data['cost_of_equity']:.2%}")
                col3.metric("Cost of Debt",     f"{wacc_data['cost_of_debt']:.2%}")
                col4.metric("Beta",             f"{wacc_data['beta']:.2f}")

                st.markdown("---")
                st.subheader("DCF Projections")
                st.dataframe(results["dcf"].style.format("{:.2f}"),
                             use_container_width=True)

                st.subheader("Implied Values")
                st.dataframe(results["implied_values"].style.format("${:.2f}"),
                             use_container_width=True)

            # ── TAB 7 COMPS ───────────────────────────────
            with tab7:
                st.subheader("Comparable Company Analysis")
                st.dataframe(results["comps"].style.format({
                    c: "{:.2f}" for c in results["comps"].columns if c != "Company"
                }), use_container_width=True)

                fig, axes = plt.subplots(1, 3, figsize=(18, 4))
                tickers_list    = results["comps"].index.tolist()
                colors          = ["#e74c3c" if t == ticker else "#1B2B4B"
                                   for t in tickers_list]

                for ax, col, title in zip(axes,
                                          ["EV/EBITDA", "P/E", "Net Margin %"],
                                          ["EV/EBITDA", "P/E", "Net Margin %"]):
                    ax.bar(tickers_list, results["comps"][col].astype(float),
                           color=colors, alpha=0.85)
                    ax.set_title(title, fontweight='bold')
                    clean_chart(ax)

                plt.tight_layout()
                st.pyplot(fig)

        except ValueError as e:
            st.error(f"❌ Data Error: {e}")
            st.info("This usually means the ticker has missing financial data.")
        except KeyError as e:
            st.error(f"❌ Missing Data: Column {e} not found")
            st.info("This ticker may have incomplete financials on Yahoo Finance.")
        except Exception as e:
            st.error(f"❌ Unexpected Error: {e}")
            st.info("Check your ticker symbol is correct and try again.")

else:
    st.info("👈 Enter company details in the sidebar and click Run Analysis to begin.")
