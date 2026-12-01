import gymnasium as gym
import numpy as np
import pandas as pd
import os

def run_evaluation(model, env_id, n_episodes=10, deterministic=True):
    #this function runs the trained policy for n_episodes and collect total reward each time
    episode_returns = []

    for _ in range(n_episodes):
        env = gym.make(env_id)
        env.reset(seed=seed * 1000 + ep)
        done = False
        episode_return = 0

        #this while loop runs one full episode until termination or timeout
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_return += reward

        episode_returns.append(episode_return)
        env.close()

    return {
        "mean_reward": float(np.mean(episode_returns)),
        "std_reward": float(np.std(episode_returns))
    }

def export_comparison(ppo_eval, a2c_eval, env_id, save_path):
    #this functions just compare PPO and A2C's mean reward and standard deviation reward colloected
    df = pd.DataFrame([
        {"env": env_id, "algorithm": "PPO", "mean_reward": ppo_eval["mean_reward"], "std_reward": ppo_eval["std_reward"]},
        {"env": env_id, "algorithm": "A2C", "mean_reward": a2c_eval["mean_reward"], "std_reward": a2c_eval["std_reward"]},
    ])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    return df
