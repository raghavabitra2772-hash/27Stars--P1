# Systematic Monthly Reversal Research Terminal

Interactive quantitative research dashboard and 15-year month-wise constituent repository analyzing monthly worst-performing stocks across **NIFTY 50 (`^NSEI`)**, **S&P 500 (`^GSPC`)**, and **NASDAQ 100 (`^NDX`)**.

## Features
- **Overview & Performance:** Cross-index strategy comparison vs. Equal-Weight Same-Stocks Baseline (survivorship audit) and Index Buy & Hold.
- **Portfolio Baskets (Live & Historical):** Combined active baskets for all 6 entry models (`0M`, `1M Lag`, `2M Lag`, `0M+2M Blend`, `Averaged 1×@0M + 1×@2M`, `3-Month Staggered`), plus month-by-month historical basket reconstruction.
- **15-Year Stock Repository:** Searchable 15-year archive (`2012–2026`, 5,400 records) with realized `0M`, `1M Lag`, `2M Lag`, `3M Hold`, and `0M+2M Averaged` returns.
- **Calendar & Lag Attribution:** Year × Month return tearsheet heatmap and Risk-Return frontier.
- **Constituent Frequency:** Most frequent monthly laggards and top rebounders over 15 years.

## Deploy on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
2. Select this repository and branch (`main`).
3. Set **Main file path** to `dashboard.py` and click **Deploy**.
