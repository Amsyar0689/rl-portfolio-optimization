import yfinance as yf
import pandas as pd

def fetch_data(tickers=['AAPL', 'JPM', 'GOOG', 'SHY'], start_date='2018-01-01', end_date='2023-01-01'):
    """
    Fetches daily Close prices for the portfolio.
    """
    print(f"Fetching data for {tickers}...")
    data = yf.download(tickers, start=start_date, end=end_date)['Close']
    
    # Handle missing values (forward fill then backward fill)
    data = data.ffill().bfill()
    
    # Calculate daily returns (useful for the environment later)
    # We leave the raw prices because the Agent needs to see the trend
    return data

if __name__ == "__main__":
    df = fetch_data()
    print(df.head())
    df.to_csv("data/portfolio_data.csv")