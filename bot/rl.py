"""Agent de Reinforcement Learning (PPO) : à chaque jour, choisir cash ou long."""

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from bot.indicators import FEATURE_COLUMNS

ACTION_TO_POSITION = {0: 0.0, 1: 1.0}  # 0 = cash, 1 = long


def _observation(features, position):
    """Observation = features normalisées + position actuelle."""
    return np.append(features, position).astype(np.float32)


class TradingEnv(gym.Env):
    """Jour t : l'agent choisit sa position, puis reçoit le rendement de t -> t+1 (moins les frais)."""

    def __init__(self, features, next_returns, fee=0.001):
        super().__init__()
        self.features = features.astype(np.float32)
        self.next_returns = next_returns
        self.fee = fee
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(features.shape[1] + 1,), dtype=np.float32
        )
        self.t = 0
        self.position = 0.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t, self.position = 0, 0.0
        return _observation(self.features[0], 0.0), {}

    def step(self, action):
        new_position = ACTION_TO_POSITION[int(action)]
        # Récompense en % (x100) : rendement de la position moins les frais de changement
        reward = 100 * (
            new_position * self.next_returns[self.t]
            - self.fee * abs(new_position - self.position)
        )
        self.position = new_position
        self.t += 1
        done = self.t >= len(self.next_returns)
        idx = min(self.t, len(self.next_returns) - 1)
        return _observation(self.features[idx], self.position), float(reward), done, False, {}


def rl_positions(train, test, fee=0.001, timesteps=20000, seed=42):
    """Entraîne PPO sur `train`, puis déroule la politique apprise sur `test`."""
    from stable_baselines3 import PPO  # import ici : SB3/torch sont lourds

    next_ret = train["close"].shift(-1) / train["close"] - 1
    data = train[FEATURE_COLUMNS][next_ret.notna()].dropna()
    if len(data) < 100:
        raise ValueError("Pas assez de données d'entraînement (augmente les années d'entraînement).")
    returns = next_ret.loc[data.index].to_numpy()

    # Normalisation calculée sur l'entraînement uniquement
    mean, std = data.mean(), data.std() + 1e-8

    def normalize(df):
        return ((df - mean) / std).clip(-5, 5)

    env = TradingEnv(normalize(data).to_numpy(), returns, fee)
    model = PPO("MlpPolicy", env, seed=seed, verbose=0, ent_coef=0.01)
    model.learn(total_timesteps=timesteps)

    # Application sur la période de test, jour par jour
    x_test = normalize(test[FEATURE_COLUMNS])
    positions = pd.Series(0.0, index=test.index)
    position = 0.0
    for i, (_, row) in enumerate(x_test.iterrows()):
        if row.isna().any():
            continue
        action, _ = model.predict(_observation(row.to_numpy(), position), deterministic=True)
        position = ACTION_TO_POSITION[int(action)]
        positions.iloc[i] = position

    return {"positions": positions}
