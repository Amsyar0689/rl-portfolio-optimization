import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

class PortfolioEnv(gym.Env):
    """
    Custom Environment that follows gym interface.
    The Agent learns to allocate portfolio weights to maximize Sharpe Ratio.
    """
    metadata = {'render.modes': ['human']}

    def __init__(self, df, window_size=30):
        super(PortfolioEnv, self).__init__()
        
        self.df = df
        self.window_size = window_size
        self.n_assets = len(df.columns)
        
        # Define Action Space: Continuous values between 0 and 1 for each asset
        # (The agent outputs raw numbers, we normalize them to sum to 100% later)
        self.action_space = spaces.Box(low=0, high=1, shape=(self.n_assets,), dtype=np.float32)
        
        # Define Observation Space: A matrix of the last 30 days of returns
        # Shape: (30 days, 4 assets)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=(window_size, self.n_assets), 
            dtype=np.float32
        )
        
        # Initialize State
        self.current_step = self.window_size

    def reset(self, seed=None, options=None):
        """
        Resets the environment to the beginning of the dataset.
        """
        super().reset(seed=seed)
        self.current_step = self.window_size
        
        # Get the first observation (First 30 days)
        observation = self._get_observation()
        info = {}
        return observation, info

    def step(self, action):
        """
        The Agent takes an action (weights), and we calculate the reward.
        """
        # 1. Normalize Action (Weights must sum to 1.0)
        weights = np.array(action)
        weights /= (weights.sum() + 1e-8) # Avoid division by zero
        
        # 2. Calculate Portfolio Return for "Tomorrow" to see if the agent made a good choice
        if self.current_step >= len(self.df) - 1:
            terminated = True
            reward = 0
            return self._get_observation(), reward, terminated, False, {}
        
        # Calculate daily returns for all assets at the current step
        # (Price_Tomorrow - Price_Today) / Price_Today
        current_prices = self.df.iloc[self.current_step].values
        next_prices = self.df.iloc[self.current_step + 1].values
        asset_returns = (next_prices - current_prices) / current_prices
        
        # Portfolio Return = Sum(Weight * Asset_Return)
        portfolio_return = np.sum(weights * asset_returns)
        
        # 3. Calculate Reward (Sharpe Ratio-ish)
        # Reward = Return * 100 (Scale it up for the AI)
        # Next Improvement: calculate rolling Sharpe over 30 days.
        reward = portfolio_return * 100 
        
        # 4. Advance Time
        self.current_step += 1
        terminated = (self.current_step >= len(self.df) - 1)
        
        # 5. Get Next Observation
        observation = self._get_observation()
        
        info = {'portfolio_return': portfolio_return}
        
        return observation, reward, terminated, False, info

    def _get_observation(self):
        """
        Returns the window of data (prices) normalized by the first price in the window.
        This helps the AI see 'relative' movements rather than raw prices (e.g. $150 vs $3000).
        """
        # Slice the dataframe window
        frame = self.df.iloc[self.current_step - self.window_size : self.current_step].values
        
        # Normalize: Divide everything by the first price in the window for stable training.
        normalized_frame = frame / (frame[0, :] + 1e-8)
        
        return normalized_frame.astype(np.float32)

    def render(self, mode='human'):
        pass