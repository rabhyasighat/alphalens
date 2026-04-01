import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

pd.set_option('display.float_format', lambda x: f'{x:,.2f}')

def calculate_wacc(stock, IS, BS, info):
    try:
        # ── COST OF DEBT ──────────────────────────────────
        interest_expense    = float(IS["Interest Expense"].dropna().abs().mean())
        total_debt          = float(BS["Total Debt"].dropna().mean())
        cost_of_debt        = interest_expense / total_debt if total_debt > 0 else 0.05

        # ── TAX RATE ──────────────────────────────────────
        tax_rate            = float((IS["Tax Provision"].dropna() / IS["EBIT"].dropna()).mean())
        tax_rate            = max(0.10, min(tax_rate, 0.35))

        # ── COST OF EQUITY (CAPM) ─────────────────────────
        risk_free_rate      = 0.04        # 10yr UK/US gilt yield
        equity_risk_premium = 0.05        # standard market premium
        beta                = float(info.get("beta", 1.0))
        beta                = max(0.5, min(beta, 2.5))
        cost_of_equity      = risk_free_rate + beta * equity_risk_premium

        # ── WEIGHTS ───────────────────────────────────────
        market_cap          = float(info.get("marketCap", 0) / 1e6)
        enterprise_value    = float(info.get("enterpriseValue", 1) / 1e6)
        weight_equity       = market_cap / enterprise_value
        weight_debt         = 1 - weight_equity
        weight_equity       = max(0, min(weight_equity, 1))
        weight_debt         = max(0, min(weight_debt, 1))

        # ── WACC ──────────────────────────────────────────
        wacc = (weight_equity * cost_of_equity) + (weight_debt * cost_of_debt * (1 - tax_rate))
        wacc = max(0.06, min(wacc, 0.20))

        return {
            "wacc"              : round(wacc, 4),
            "cost_of_equity"    : round(cost_of_equity, 4),
            "cost_of_debt"      : round(cost_of_debt, 4),
            "beta"              : round(beta, 2),
            "weight_equity"     : round(weight_equity, 4),
            "weight_debt"       : round(weight_debt, 4),
            "tax_rate"          : round(tax_rate, 4),
            "risk_free_rate"    : risk_free_rate,
            "equity_risk_premium": equity_risk_premium,
        }

    except Exception as e:
        print(f"⚠️ WACC calculation failed: {e} — using default 10%")
        return {"wacc": 0.10, "cost_of_equity": 0.09, "cost_of_debt": 0.05,
                "beta": 1.0, "weight_equity": 0.8, "weight_debt": 0.2,
                "tax_rate": 0.25, "risk_free_rate": 0.04, "equity_risk_premium": 0.05}

def run_analysis(ticker, company_name, peers,
                 revenue_growth_rates   = [0.08, 0.07, 0.06, 0.05, 0.05],
                 ebitda_margin_target   = 0.25,
                 capex_pct_revenue      = 0.05,
                 nwc_pct_revenue        = 0.03,
                 terminal_growth_rate   = 0.025,
                 discount_rate          = 0.10):

    print(f"\n{'='*60}")
    print(f"  INVESTMENT ANALYSIS — {company_name} ({ticker})")
    print(f"{'='*60}\n")

    # ── 1. DATA PULL ──────────────────────────────────────────
    stock   = yf.Ticker(ticker)
    info    = stock.info
    hist    = stock.history(period="5y")

    def clean_financials(df):
        df          = df.T.copy()
        df.index    = pd.to_datetime(df.index).year
        df.index.name = "Year"
        df          = df / 1e6
        return df.round(2)

    IS  = clean_financials(stock.financials)
    BS  = clean_financials(stock.balance_sheet)
    CF  = clean_financials(stock.cashflow)

    market_cap          = float(info.get("marketCap") / 1e6)
    current_price       = float(info.get("currentPrice"))
    book_value          = float(info.get("bookValue", 0))
    eps                 = info.get("trailingEps")
    forward_eps         = info.get("forwardEps")
    shares_outstanding  = float(info.get("sharesOutstanding") / 1e6)
    enterprise_value    = float(info.get("enterpriseValue") / 1e6)
    ebitda_ttm          = float(info.get("ebitda") / 1e6)
    revenue_ttm         = float(info.get("totalRevenue") / 1e6)
    fcf_ttm             = float(info.get("freeCashflow", 0) / 1e6)

    print("✅ Step 1 — Data pulled")

    # ── WACC ──────────────────────────────────────────────
    wacc_data       = calculate_wacc(stock, IS, BS, info)
    discount_rate   = wacc_data["wacc"]

    print(f"✅ WACC calculated: {discount_rate:.2%}")
    print(f"   Beta            : {wacc_data['beta']}")
    print(f"   Cost of Equity  : {wacc_data['cost_of_equity']:.2%}")
    print(f"   Cost of Debt    : {wacc_data['cost_of_debt']:.2%}")
    print(f"   Weight Equity   : {wacc_data['weight_equity']:.2%}")
    print(f"   Weight Debt     : {wacc_data['weight_debt']:.2%}")
    
    # ── 2. PROFITABILITY ──────────────────────────────────────
    revenue         = IS["Total Revenue"]
    gross_profit    = IS["Gross Profit"]
    ebitda          = IS["EBITDA"]
    ebit            = IS["EBIT"]
    net_income      = IS["Net Income"]
    tax             = IS["Tax Provision"]
    interest_exp    = IS["Interest Expense"].abs()
    total_assets    = BS["Total Assets"]
    total_equity    = BS["Stockholders Equity"]
    total_debt      = BS["Total Debt"]
    cash            = BS["Cash And Cash Equivalents"]

    profitability                           = pd.DataFrame(index=IS.index)
    profitability["Gross Margin %"]         = (gross_profit / revenue * 100).round(2)
    profitability["EBITDA Margin %"]        = (ebitda / revenue * 100).round(2)
    profitability["EBIT Margin %"]          = (ebit / revenue * 100).round(2)
    profitability["Net Margin %"]           = (net_income / revenue * 100).round(2)
    profitability["ROE %"]                  = (net_income / total_equity * 100).round(2)
    profitability["ROA %"]                  = (net_income / total_assets * 100).round(2)
    tax_rate                                = float((tax / ebit).mean())
    nopat                                   = ebit * (1 - tax_rate)
    invested_capital                        = total_debt + total_equity
    profitability["ROIC %"]                 = (nopat / invested_capital * 100).round(2)

    print("✅ Step 2 — Profitability calculated")

    # ── 3. LEVERAGE ───────────────────────────────────────────
    net_debt            = total_debt - cash

    leverage                                = pd.DataFrame(index=IS.index)
    leverage["Debt to Equity"]              = (total_debt / total_equity).round(2)
    leverage["Debt to Assets"]              = (total_debt / total_assets).round(2)
    leverage["Net Debt / EBITDA"]           = (net_debt / ebitda).round(2)
    leverage["Interest Coverage (x)"]       = (ebit / interest_exp).round(2)
    leverage["Equity Multiplier"]           = (total_assets / total_equity).round(2)

    print("✅ Step 3 — Leverage calculated")

    # ── 4. LIQUIDITY ──────────────────────────────────────────
    current_assets      = BS["Current Assets"]
    current_liabilities = BS["Current Liabilities"]
    inventory           = BS["Inventory"]
    receivables         = BS["Accounts Receivable"]
    operating_cashflow  = CF["Operating Cash Flow"]

    liquidity                               = pd.DataFrame(index=BS.index)
    liquidity["Current Ratio"]              = (current_assets / current_liabilities).round(2)
    liquidity["Quick Ratio"]                = ((current_assets - inventory) / current_liabilities).round(2)
    liquidity["Cash Ratio"]                 = (cash / current_liabilities).round(2)
    liquidity["Operating CF Ratio"]         = (operating_cashflow / current_liabilities).round(2)
    liquidity["Working Capital ($M)"]       = (current_assets - current_liabilities).round(2)

    print("✅ Step 4 — Liquidity calculated")

    # ── 5. OPERATIONAL EFFICIENCY ─────────────────────────────
    cogs                = IS["Cost Of Revenue"]
    payables            = BS["Accounts Payable"]
    fixed_assets        = BS["Net PPE"]

    operational                                     = pd.DataFrame(index=IS.index)
    operational["Asset Turnover"]                   = (revenue / total_assets).round(2)
    operational["Fixed Asset Turnover"]             = (revenue / fixed_assets).round(2)
    operational["Inventory Turnover"]               = (cogs / inventory).round(2)
    operational["Receivables Turnover"]             = (revenue / receivables).round(2)
    operational["Payables Turnover"]                = (cogs / payables).round(2)
    operational["Days Sales Outstanding"]           = (365 / operational["Receivables Turnover"]).round(2)
    operational["Days Inventory Outstanding"]       = (365 / operational["Inventory Turnover"]).round(2)
    operational["Days Payable Outstanding"]         = (365 / operational["Payables Turnover"]).round(2)
    operational["Cash Conversion Cycle"]            = (
        operational["Days Sales Outstanding"] +
        operational["Days Inventory Outstanding"] -
        operational["Days Payable Outstanding"]
    ).round(2)

    print("✅ Step 5 — Operational efficiency calculated")

    # ── 6. INVESTMENT & FCF ───────────────────────────────────
    capex               = CF["Capital Expenditure"].abs()
    depreciation        = CF["Depreciation And Amortization"]
    free_cash_flow      = operating_cashflow - capex

    investment                              = pd.DataFrame(index=CF.index)
    investment["Free Cash Flow ($M)"]       = free_cash_flow.round(2)
    investment["FCF Margin %"]              = (free_cash_flow / revenue * 100).round(2)
    investment["CapEx / Revenue %"]         = (capex / revenue * 100).round(2)
    investment["CapEx / Depreciation"]      = (capex / depreciation).round(2)
    investment["FCF / Net Income"]          = (free_cash_flow / net_income).round(2)
    investment["FCF Yield %"]               = (free_cash_flow / invested_capital * 100).round(2)
    investment["FCF Growth %"]              = (free_cash_flow.pct_change() * 100).round(2)

    print("✅ Step 6 — Investment & FCF calculated")

    # ── 7. MARKET VALUATION ───────────────────────────────────
    valuation = {
        "P/E (Trailing)"        : round(current_price / eps, 2) if eps else None,
        "P/E (Forward)"         : round(current_price / forward_eps, 2) if forward_eps else None,
        "P/B Ratio"             : round(current_price / book_value, 2) if book_value else None,
        "EV/EBITDA"             : round(enterprise_value / ebitda_ttm, 2) if ebitda_ttm else None,
        "EV/Revenue"            : round(enterprise_value / revenue_ttm, 2) if revenue_ttm else None,
        "P/FCF"                 : round(market_cap / fcf_ttm, 2) if fcf_ttm else None,
        "Market Cap ($M)"       : round(market_cap, 2),
        "Enterprise Value ($M)" : round(enterprise_value, 2),
        "Market vs Book"        : round(market_cap / (book_value * shares_outstanding), 2) if book_value else None,
    }

    print("✅ Step 7 — Market valuation calculated")

    # ── 8. DCF ────────────────────────────────────────────────
    projection_years    = 5
    base_revenue        = float(IS["Total Revenue"].dropna().iloc[-1])
    base_ebitda_margin  = float((IS["EBITDA"].dropna() / IS["Total Revenue"].dropna()).iloc[-1])
    da_avg              = float(CF["Depreciation And Amortization"].dropna().mean())

    dcf                         = pd.DataFrame()
    dcf["Year"]                 = [f"Y+{i+1}" for i in range(projection_years)]
    projected_revenue           = []
    rev                         = base_revenue

    for g in revenue_growth_rates:
        rev = rev * (1 + g)
        projected_revenue.append(round(rev, 2))

    dcf["Revenue ($M)"]         = projected_revenue
    dcf["EBITDA Margin %"]      = [round(base_ebitda_margin + (ebitda_margin_target - base_ebitda_margin) * (i+1)/projection_years, 4) for i in range(projection_years)]
    dcf["EBITDA ($M)"]          = (dcf["Revenue ($M)"] * dcf["EBITDA Margin %"]).round(2)
    dcf["D&A ($M)"]             = da_avg
    dcf["EBIT ($M)"]            = (dcf["EBITDA ($M)"] - dcf["D&A ($M)"]).round(2)
    dcf["NOPAT ($M)"]           = (dcf["EBIT ($M)"] * (1 - tax_rate)).round(2)
    dcf["CapEx ($M)"]           = (dcf["Revenue ($M)"] * capex_pct_revenue).round(2)
    dcf["Change NWC ($M)"]      = (dcf["Revenue ($M)"] * nwc_pct_revenue).round(2)
    dcf["FCF ($M)"]             = (dcf["NOPAT ($M)"] + dcf["D&A ($M)"] - dcf["CapEx ($M)"] - dcf["Change NWC ($M)"]).round(2)
    dcf                         = dcf.set_index("Year")

    discount_factors            = [1 / (1 + discount_rate)**i for i in range(1, projection_years + 1)]
    dcf["Discount Factor"]      = [round(d, 4) for d in discount_factors]
    dcf["PV of FCF ($M)"]       = (dcf["FCF ($M)"] * dcf["Discount Factor"]).round(2)

    terminal_fcf                = float(dcf["FCF ($M)"].iloc[-1]) * (1 + terminal_growth_rate)
    terminal_value              = terminal_fcf / (discount_rate - terminal_growth_rate)
    pv_terminal_value           = float(terminal_value * discount_factors[-1])
    pv_fcfs                     = float(dcf["PV of FCF ($M)"].sum())
    net_debt_scalar             = float((BS["Total Debt"] - BS["Cash And Cash Equivalents"]).dropna().iloc[0])
    equity_value                = float(pv_fcfs + pv_terminal_value - net_debt_scalar)
    intrinsic_value_ps          = float(equity_value / shares_outstanding)
    upside                      = (intrinsic_value_ps - current_price) / current_price * 100

    print("✅ Step 8 — DCF calculated")

    # ── 9. COMPS ──────────────────────────────────────────────
    peers_data = {}
    for p in peers:
        try:
            pt              = yf.Ticker(p)
            pi              = pt.info
            peers_data[p]   = {
                "Company"       : pi.get("shortName"),
                "Market Cap ($M)": round(float(pi.get("marketCap", 0) / 1e6), 2),
                "EV ($M)"       : round(float(pi.get("enterpriseValue", 0) / 1e6), 2),
                "Revenue ($M)"  : round(float(pi.get("totalRevenue", 0) / 1e6), 2),
                "EBITDA ($M)"   : round(float(pi.get("ebitda", 0) / 1e6), 2),
                "P/E"           : round(float(pi.get("trailingPE", 0)), 2),
                "EV/EBITDA"     : round(float(pi.get("enterpriseToEbitda", 0)), 2),
                "EV/Revenue"    : round(float(pi.get("enterpriseToRevenue", 0)), 2),
                "P/B"           : round(float(pi.get("priceToBook", 0)), 2),
                "Net Margin %"  : round(float(pi.get("profitMargins", 0)) * 100, 2),
                "ROE %"         : round(float(pi.get("returnOnEquity", 0)) * 100, 2),
                "Gross Margin %": round(float(pi.get("grossMargins", 0)) * 100, 2),
            }
        except Exception as e:
            print(f"⚠️ Could not pull {p}: {e}")

    peers_data[ticker] = {
        "Company"       : company_name,
        "Market Cap ($M)": round(market_cap, 2),
        "EV ($M)"       : round(enterprise_value, 2),
        "Revenue ($M)"  : round(revenue_ttm, 2),
        "EBITDA ($M)"   : round(ebitda_ttm, 2),
        "P/E"           : round(float(valuation["P/E (Trailing)"]), 2),
        "EV/EBITDA"     : round(float(valuation["EV/EBITDA"]), 2),
        "EV/Revenue"    : round(float(valuation["EV/Revenue"]), 2),
        "P/B"           : round(float(valuation["P/B Ratio"]), 2),
        "Net Margin %"  : round(float(profitability["Net Margin %"].iloc[0]), 2),
        "ROE %"         : round(float(profitability["ROE %"].iloc[0]), 2),
        "Gross Margin %": round(float(profitability["Gross Margin %"].iloc[0]), 2),
    }

    comps                   = pd.DataFrame(peers_data).T
    comps.index.name        = "Ticker"

    peer_median_pe          = float(comps.loc[comps.index != ticker, "P/E"].astype(float).median())
    peer_median_ev_ebitda   = float(comps.loc[comps.index != ticker, "EV/EBITDA"].astype(float).median())
    peer_median_ev_rev      = float(comps.loc[comps.index != ticker, "EV/Revenue"].astype(float).median())
    eps_latest              = float(IS["Net Income"].dropna().iloc[0]) / shares_outstanding

    implied_pe              = round(peer_median_pe * eps_latest, 2)
    implied_ev_ebitda       = round(((peer_median_ev_ebitda * ebitda_ttm) - net_debt_scalar) / shares_outstanding, 2)
    implied_ev_rev          = round(((peer_median_ev_rev * revenue_ttm) - net_debt_scalar) / shares_outstanding, 2)
    implied_avg             = round(float(np.mean([implied_pe, implied_ev_ebitda, implied_ev_rev])), 2)

    implied_values = pd.DataFrame({
        "Method"            : ["P/E Implied", "EV/EBITDA Implied", "EV/Revenue Implied", "Average Implied", "DCF Intrinsic", "Current Price"],
        "Value per Share"   : [implied_pe, implied_ev_ebitda, implied_ev_rev, implied_avg, intrinsic_value_ps, current_price],
    }).set_index("Method")

    print("✅ Step 9 — Comps calculated")

    # ── 10. BUY / HOLD / SELL ─────────────────────────────────
    scores = {}

    p_score = 0
    if float(profitability["Net Margin %"].mean()) > 10:    p_score += 1
    if float(profitability["ROE %"].mean()) > 15:           p_score += 1
    if float(profitability["ROIC %"].mean()) > 10:          p_score += 1
    scores["Profitability"] = p_score

    l_score = 0
    if float(leverage["Debt to Equity"].mean()) < 1:        l_score += 1
    if float(leverage["Net Debt / EBITDA"].mean()) < 2:     l_score += 1
    if float(leverage["Interest Coverage (x)"].mean()) > 5: l_score += 1
    scores["Leverage"] = l_score

    lq_score = 0
    if float(liquidity["Current Ratio"].mean()) > 2:        lq_score += 1
    if float(liquidity["Quick Ratio"].mean()) > 1:          lq_score += 1
    if float(liquidity["Operating CF Ratio"].mean()) > 1:   lq_score += 1
    scores["Liquidity"] = lq_score

    op_score = 0
    if float(operational["Asset Turnover"].mean()) > 1:             op_score += 1
    if float(operational["Cash Conversion Cycle"].mean()) < 60:     op_score += 1
    if float(operational["Days Sales Outstanding"].mean()) < 45:    op_score += 1
    scores["Operations"] = op_score

    fcf_score = 0
    if float(investment["FCF Margin %"].mean()) > 10:               fcf_score += 1
    if float(investment["FCF Growth %"].dropna().mean()) > 0:       fcf_score += 1
    if float(investment["CapEx / Depreciation"].mean()) < 1.5:      fcf_score += 1
    scores["FCF & Investment"] = fcf_score

    v_score = 0
    if upside > 20:                                                  v_score += 1
    if float(implied_avg) > current_price:                           v_score += 1
    if float(valuation["EV/EBITDA"]) < peer_median_ev_ebitda:       v_score += 1
    scores["Valuation"] = v_score

    total_score     = sum(scores.values())
    max_score       = len(scores) * 3
    score_pct       = total_score / max_score * 100

    if score_pct >= 70:
        recommendation  = "BUY"
        rec_color       = "green"
    elif score_pct >= 45:
        recommendation  = "HOLD"
        rec_color       = "orange"
    else:
        recommendation  = "SELL"
        rec_color       = "red"

    print("✅ Step 10 — Recommendation generated")

    # ── FINAL OUTPUT ──────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  FINAL RECOMMENDATION : {recommendation}")
    print(f"  SCORE                : {total_score}/{max_score} ({score_pct:.0f}%)")
    print(f"  DCF UPSIDE           : {upside:+.1f}%")
    print(f"  INTRINSIC VALUE      : ${intrinsic_value_ps:.2f} vs ${current_price:.2f}")
    print(f"{'='*60}\n")

    return {
        "profitability"     : profitability,
        "leverage"          : leverage,
        "liquidity"         : liquidity,
        "operational"       : operational,
        "investment"        : investment,
        "valuation"         : valuation,
        "dcf"               : dcf,
        "comps"             : comps,
        "implied_values"    : implied_values,
        "scores"            : scores,
        "recommendation"    : recommendation,
        "intrinsic_value_ps": intrinsic_value_ps,
        "current_price"     : current_price,
        "upside"            : upside,
        "wacc_data"         : wacc_data,
    }