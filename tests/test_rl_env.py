import numpy as np

from bot.rl import TradingEnv


def test_env_recompense_frais_et_fin_d_episode():
    features = np.zeros((4, 3))
    returns = np.array([0.01, -0.02, 0.03, 0.0])
    env = TradingEnv(features, returns, fee=0.001)
    obs, _ = env.reset()
    assert obs.shape == (4,)

    _, reward, done, _, _ = env.step(1)      # passe long : +1 % moins 0,1 % de frais
    assert abs(reward - 0.9) < 1e-9 and not done
    _, reward, done, _, _ = env.step(1)      # reste long : -2 %, pas de frais
    assert abs(reward - (-2.0)) < 1e-9
    _, reward, done, _, _ = env.step(0)      # repasse cash : 0 % moins frais
    assert abs(reward - (-0.1)) < 1e-9
    _, _, done, _, _ = env.step(0)
    assert done
