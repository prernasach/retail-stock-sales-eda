# Retail Stock Price & Sales Correlation EDA

## The Business Problem
Do stock prices reflect underlying retail sales performance? Which retailers are over/undervalued relative to their growth? Can quarterly sales trends predict stock price movements?

## Dataset
This project uses simulated data modelled on real market patterns. To use real data:
- **yfinance** (easiest, no login) — `pip install yfinance` pulls live stock data for AMZN, WMT, TGT, COST etc.
- **Kaggle "S&P 500 Stock Data"** — historical price data for all S&P 500 companies
- **FRED Economic Data** — free retail sales series at fred.stlouisfed.org

Replace `generate_data()` with the `load_real_data()` function already in the script to switch to yfinance.

## Key Findings
1. **Revenue growth and stock returns are correlated but with a lag** — the market prices in expectations before results arrive
2. **E-commerce retailers** show higher volatility relative to their sales growth compared to brick-and-mortar
3. **P/S ratio dispersion** is widest during macro uncertainty — some retailers trade at 2x while others at 0.5x on similar growth
4. **Q4 sales beats** have the strongest stock price impact of any quarter

## Charts

### 1. Stock Price Performance Over Time
![Price Performance](images/01_price_performance.png)

### 2. Revenue vs Stock Returns
![Revenue vs Returns](images/02_revenue_vs_returns.png)

### 3. Valuation Comparison (P/S Ratio)
![Valuation](images/03_valuation_comparison.png)

### 4. Revenue Growth by Retailer
![Revenue Growth](images/04_revenue_growth.png)

### 5. Correlation Heatmap
![Correlation](images/05_correlation_heatmap.png)

## How to Run
1. `pip install pandas numpy matplotlib seaborn scipy`
2. `python eda.py`
3. Charts saved to `/outputs/`

## Tools Used
Python · pandas · numpy · matplotlib · seaborn · scipy