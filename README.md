# Autonomous Portfolio Rebalancing Agent (Deep Reinforcement Learning)

### 📊 Project Overview
This project applies **Deep Reinforcement Learning (DRL)** to autonomous portfolio management. Using a custom OpenAI Gym environment, I trained a **Proximal Policy Optimization (PPO)** agent to actively rebalance a multi-asset portfolio (Stocks & Bonds) with the goal of maximizing risk-adjusted returns (Sharpe Ratio).

The agent was backtested on unseen data during the **2022 Bear Market**. The results demonstrate that the AI successfully learned **"Regime Detection,"** autonomously rotating capital into Safe Haven assets (Bonds) during volatility spikes, achieving significant **Defensive Alpha** compared to a standard buy-and-hold benchmark.

### 🚀 Key Features
* **Custom Trading Environment:** Built a custom `Gymnasium` environment simulating realistic portfolio constraints, transaction logic, and continuous action spaces for dynamic asset allocation.
* **Deep RL Agent (PPO):** Implemented the **Proximal Policy Optimization** algorithm using `Stable Baselines3`, chosen for its stability in continuous control tasks.
* **Explainable AI (XAI):** Developed a "Brain Scan" visualization technique to interpret the agent's decision-making process, revealing clear strategic pivots between "Risk-On" (Tech) and "Risk-Off" (Bonds).
* **Robust Backtesting:** Validated performance on out-of-sample data (2022–2023), proving the agent's ability to minimize drawdown during market crashes.

### 🛠️ Tech Stack
* **Python 3.10+**
* **AI/ML:** `Stable Baselines3`, `Gymnasium` (OpenAI Gym), `PyTorch`
* **Data Engineering:** `pandas`, `yfinance`, `numpy`
* **Visualization:** `matplotlib`, `seaborn`

### 📂 Repository Structure
```text
├── data/                   # Historical price data (Cached CSVs)
├── models/                 # Trained PPO Agent (.zip files)
├── notebooks/              # Jupyter Notebooks for narrative analysis
│   └── rl_report.ipynb     # The "Brain Scan" and Performance Report
├── src/                    # Modular source code
│   ├── __init__.py
│   ├── env.py              # Custom Trading Environment Class
│   └── data_loader.py      # Yahoo Finance Data Ingestion
├── main.py                 # Training Script (The "Gym")
├── visualize_agent.py      # Backtesting Script
├── requirements.txt        # Project dependencies
└── README.md
```

### 📈 Key Insights

1.  **TDefensive Alpha Generation:** During the 2022 Bear Market, the AI Agent outperformed the Equal-Weight Benchmark by +11% (Relative Alpha). While the market suffered a drawdown of -17.8%, the agent limited losses to -6.8%, proving that the reward function successfully taught the agent to prioritize capital preservation.
    
2.  **Emergent Regime Detection:** The "Brain Scan" analysis reveals that the agent autonomously identified the 2022 downtrend. It allocated 40–60% of capital into SHY (Treasury Bonds) during peak volatility months (May & Sept 2022), effectively "hiding" in safe havens until the market stabilized.
    
3.  **Dynamic Pivot Strategy:** The agent is not permanently bearish. During the August 2022 Rally, the agent aggressively rotated back into Tech (AAPL/GOOG) to capture upside, before immediately reverting to a defensive stance when the rally failed in September. This demonstrates sophisticated, active trend-following behavior.

### 💻 How to Run

1.  **Clone the repository**
```bash
git clone [https://github.com/Amsyar0689/rl-portfolio-optimization.git](https://github.com/Amsyar0689/rl-portfolio-optimization.git)
cd rl-portfolio-optimization
```

2.  **Install Dependencies**
```bash
pip install -r requirements.txt
```

3.  **Fetch Data**  Run the data loader to fetch the latest stock prices from Yahoo Finance:  
```bash
python -m src.data_loader
```

4.  **Train the AI Agent**  Train the PPO model from scratch (this takes a few minutes):
```bash
python main.py
```

5.  **Visualize Performance**  Run the backtest script to see the AI vs. Benchmark chart:
```bash
python visualize_agent.py
```
Or open `notebooks/rl_report.ipynb` for the deep-dive analysis.