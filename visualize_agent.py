import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from src.env import PortfolioEnv

# --- CONFIGURATION ---
MODEL_PATH = "models/ppo_portfolio_agent.zip"
DATA_PATH = "data/portfolio_data.csv"
TEST_START_DATE = "2022-01-01"  # We test on the last year (Unseen data)

# 1. Load Data
df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)

# Filter for Test Data Only
test_df = df[df.index >= TEST_START_DATE]
print(f"Test Data Shape: {test_df.shape}")

# 2. Load Trained Model
model = PPO.load(MODEL_PATH)

# 3. Run Simulation
env = PortfolioEnv(test_df)
obs, _ = env.reset()
done = False

portfolio_values = [1.0] # Start with $1.00 (Normalized)
benchmark_values = [1.0] # Equal Weight Benchmark

# For Benchmark: Equal weights (25% each if 4 assets)
n_assets = len(test_df.columns)
equal_weights = np.array([1/n_assets] * n_assets)

print("Running Backtest...")

while not done:
    # --- AI STRATEGY ---
    action, _states = model.predict(obs)
    
    # Normalize AI weights
    ai_weights = action / (action.sum() + 1e-8)
    
    # Calculate Daily Return
    current_step = env.current_step
    if current_step >= len(test_df) - 1:
        break
        
    current_prices = test_df.iloc[current_step].values
    next_prices = test_df.iloc[current_step + 1].values
    asset_returns = (next_prices - current_prices) / current_prices
    
    # AI Return
    ai_daily_return = np.sum(ai_weights * asset_returns)
    portfolio_values.append(portfolio_values[-1] * (1 + ai_daily_return))
    
    # Benchmark Return (Equal Weight)
    bench_daily_return = np.sum(equal_weights * asset_returns)
    benchmark_values.append(benchmark_values[-1] * (1 + bench_daily_return))
    
    # Step Environment
    obs, rewards, done, _, _ = env.step(action)

# 4. Plot Results
plt.figure(figsize=(12, 6))
plt.plot(test_df.index[:len(portfolio_values)], portfolio_values, label='AI Agent (PPO)', color='green', linewidth=2)
plt.plot(test_df.index[:len(benchmark_values)], benchmark_values, label='Benchmark (Equal Weight)', color='gray', linestyle='--')

plt.title(f'AI vs. Benchmark Performance ({TEST_START_DATE} - Present)', fontsize=16)
plt.ylabel('Cumulative Return (Normalized)')
plt.xlabel('Date')
plt.legend()
plt.grid(True, alpha=0.3)

# Save Chart
plt.savefig("output_chart.png")
print("Chart saved to output_chart.png")
plt.show()