import gymnasium as gym
import numpy as np
import pandas as pd
import os

def evaluate_model(model, env_id, n_episodes=10, deterministic=True):
    rewards = []

    for _ in range(n_episodes):
        env = gym.make(env_id)
        obs, _ = env.reset()
        done = False
        total_reward = 0

        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward

        rewards.append(total_reward)
        env.close()

    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards))
    }

def save_eval_results(ppo_eval, a2c_eval, save_path):
    df = pd.DataFrame([
        {"algorithm": "PPO", "mean_reward": ppo_eval["mean_reward"], "std_reward": ppo_eval["std_reward"]},
        {"algorithm": "A2C", "mean_reward": a2c_eval["mean_reward"], "std_reward": a2c_eval["std_reward"]},
    ])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    return df