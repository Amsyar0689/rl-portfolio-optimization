import pandas as pd
import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from src.env import PortfolioEnv

# 1. Load Data
df = pd.read_csv("data/portfolio_data.csv", index_col=0, parse_dates=True)
print(f"Data loaded. Shape: {df.shape}")

# 2. Create the Environment
# We wrap it in DummyVecEnv because Stable Baselines expects a vectorized environment
env = DummyVecEnv([lambda: PortfolioEnv(df)])

# 3. Initialize the AI Agent (PPO)
# MlpPolicy means "Multi-Layer Perceptron" (Standard Neural Network)
model = PPO("MlpPolicy", env, verbose=1, learning_rate=0.0003)

# 4. Train the Agent
print("Starting Training...")
model.learn(total_timesteps=20000)
print("Training Complete!")

# 5. Save the Model
if not os.path.exists("models"):
    os.makedirs("models")
model.save("models/ppo_portfolio_agent")
print("Model saved to models/ppo_portfolio_agent.zip")

# --- OPTIONAL: Quick Test ---
print("\n--- Testing the Agent ---")
obs = env.reset()
done = False
total_reward = 0

while not done:
    action, _states = model.predict(obs)
    obs, rewards, done, info = env.step(action)
    total_reward += rewards

print(f"Total Test Reward: {total_reward}")