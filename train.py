import os
import random
import numpy as np
import torch
import gymnasium as gym

import configs
from callbacks import MetricsLogger

from stable_baselines3 import PPO, A2C
from stable_baselines3.common.monitor import Monitor


def set_seed(seed):
    #this function fixs all random sources so runs are reproducible across machines
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def setup_env(env_id, seed, monitor_log_path=None):
    env = gym.make(env_id)
    env.reset(seed=seed)
    env.action_space.seed(seed)

    #Monitor wrapper tracks episode rewards/lengths automatically for SB3
    if monitor_log_path is not None:
        os.makedirs(os.path.dirname(monitor_log_path), exist_ok=True)
        env = Monitor(env, filename=monitor_log_path)
    else:
        env = Monitor(env)

    return env

def create_ppo_model(env, seed):
    model = PPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        seed=seed,
        **configs.ppo_params
    )
    return model

def create_a2c_model(env, seed):
    model = A2C(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        seed=seed,
        **configs.a2c_params
    )
    return model

#this function is the pipeline of training ppo
def train_ppo(env_id=None, seed=0, timesteps=None):
    if env_id is None:
        env_id = configs.DEFAULT_ENV

    if timesteps is None:
        timesteps = configs.ENV_TIMESTEPS.get(env_id, 200_000)

    set_seed(seed) #lock all the random number gens to the same seed to make sure the run is reproducible

    log_dir = os.path.join(configs.RESULTS_DIR, "logs", "ppo", env_id)
    model_dir = os.path.join(configs.RESULTS_DIR, "models", "ppo", env_id)

    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    monitor_log_path = os.path.join(log_dir, f"monitor_seed{seed}.csv")
    metrics_save_path = os.path.join(log_dir, f"train_metrics_seed{seed}.csv")
    model_path = os.path.join(model_dir, f"ppo_{env_id}_seed{seed}")

    env = setup_env(env_id, seed, monitor_log_path=monitor_log_path)

    #this logs every needed metrics
    callback = MetricsLogger(
        log_freq=configs.log_freq,
        save_path=metrics_save_path,
        verbose=0
    )

    model = create_ppo_model(env, seed) #build the ppo model with all the hyperparams from configs

    model.learn(
        total_timesteps=timesteps,
        callback=callback,
        progress_bar=True
    )

    if configs.SAVE_MODEL:
        model.save(model_path)

    df = callback.get_log_dataframe()
    env.close()

    return model, df

#this function is the pipeline of training a2c
def train_a2c(env_id=None, seed=0, timesteps=None):
    if env_id is None:
        env_id = configs.DEFAULT_ENV

    if timesteps is None:
        timesteps = configs.ENV_TIMESTEPS.get(env_id, 200_000)

    set_seed(seed) #lock all the random number gens to the same seed to make sure the run is reproducible

    log_dir = os.path.join(configs.RESULTS_DIR, "logs", "a2c", env_id)
    model_dir = os.path.join(configs.RESULTS_DIR, "models", "a2c", env_id)

    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    monitor_log_path = os.path.join(log_dir, f"monitor_seed{seed}.csv")
    metrics_save_path = os.path.join(log_dir, f"train_metrics_seed{seed}.csv")
    model_path = os.path.join(model_dir, f"a2c_{env_id}_seed{seed}")

    env = setup_env(env_id, seed, monitor_log_path=monitor_log_path)

    #this logs every needed metrics
    callback = MetricsLogger(
        log_freq=configs.log_freq,
        save_path=metrics_save_path,
        verbose=0
    )

    model = create_a2c_model(env, seed) #build the a2c model with all the hyperparams from configs

    model.learn(
        total_timesteps=timesteps,
        callback=callback,
        progress_bar=True
    )

    if configs.SAVE_MODEL:
        model.save(model_path)

    df = callback.get_log_dataframe()
    env.close()

    return model, df