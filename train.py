import os
import random
import numpy as np
import torch
import gymnasium as gym

import configs
from callbacks import TrainingCallback

from stable_baselines3 import PPO, A2C
from stable_baselines3.common.monitor import Monitor


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def make_env(env_id, seed, monitor_path=None):
    env = gym.make(env_id)
    env.reset(seed=seed)
    env.action_space.seed(seed)

    if monitor_path is not None:
        os.makedirs(os.path.dirname(monitor_path), exist_ok=True)
        env = Monitor(env, filename=monitor_path)
    else:
        env = Monitor(env)

    return env


def build_ppo(env, seed):
    model = PPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        seed=seed,
        **configs.PPO_CONFIG
    )
    return model


def build_a2c(env, seed):
    model = A2C(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        seed=seed,
        **configs.A2C_CONFIG
    )
    return model


def train_ppo(env_id=None, seed=0, timesteps=None):
    if env_id is None:
        env_id = configs.ENV

    # fall back to per-env config, then global default
    if timesteps is None:
        timesteps = configs.ENV_TIMESTEPS.get(env_id, 200_000)

    set_seed(seed)

    log_dir = os.path.join(configs.RESULTS_DIR, "logs", "ppo", env_id)
    model_dir = os.path.join(configs.RESULTS_DIR, "models", "ppo", env_id)

    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    monitor_path = os.path.join(log_dir, f"monitor_seed{seed}.csv")
    callback_csv_path = os.path.join(log_dir, f"train_metrics_seed{seed}.csv")
    model_path = os.path.join(model_dir, f"ppo_{env_id}_seed{seed}")

    env = make_env(env_id, seed, monitor_path=monitor_path)

    callback = TrainingCallback(
        log_interv=configs.LOG_INTERV,
        save_path=callback_csv_path,
        verbose=0
    )

    model = build_ppo(env, seed)

    model.learn(
        total_timesteps=timesteps,
        callback=callback,
        progress_bar=True
    )

    if configs.SAVE_MODEL:
        model.save(model_path)

    df = callback.get_dataframe()
    env.close()

    return model, df


def train_a2c(env_id=None, seed=0, timesteps=None):
    if env_id is None:
        env_id = configs.ENV

    # fall back to per-env config, then global default
    if timesteps is None:
        timesteps = configs.ENV_TIMESTEPS.get(env_id, 200_000)

    set_seed(seed)

    log_dir = os.path.join(configs.RESULTS_DIR, "logs", "a2c", env_id)
    model_dir = os.path.join(configs.RESULTS_DIR, "models", "a2c", env_id)

    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    monitor_path = os.path.join(log_dir, f"monitor_seed{seed}.csv")
    callback_csv_path = os.path.join(log_dir, f"train_metrics_seed{seed}.csv")
    model_path = os.path.join(model_dir, f"a2c_{env_id}_seed{seed}")

    env = make_env(env_id, seed, monitor_path=monitor_path)

    callback = TrainingCallback(
        log_interv=configs.LOG_INTERV,
        save_path=callback_csv_path,
        verbose=0
    )

    model = build_a2c(env, seed)

    model.learn(
        total_timesteps=timesteps,
        callback=callback,
        progress_bar=True
    )

    if configs.SAVE_MODEL:
        model.save(model_path)

    df = callback.get_dataframe()
    env.close()

    return model, df
