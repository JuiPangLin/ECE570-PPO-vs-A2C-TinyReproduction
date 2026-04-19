import os

ENVS = ["CartPole-v1", "LunarLander-v3", "Acrobot-v1"]
ENV = "CartPole-v1"
EVAL_EPISODE = 10
SEEDS = [0, 1, 2]

# LunarLander needs more steps to converge than the other two
ENV_TIMESTEPS = {
    "CartPole-v1": 200_000,
    "LunarLander-v3": 500_000,
    "Acrobot-v1": 200_000,
}

# PPO hyperparameters
PPO_CONFIG = {
    "learning_rate": 3e-4,
    "n_steps": 2048,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.0,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
}

# A2C hyperparameters (Base)
A2C_CONFIG = {
    "learning_rate": 7e-4,
    "n_steps": 5,
    "gamma": 0.99,
    "gae_lambda": 1.0,
    "ent_coef": 0.0,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
}

# log/save
BASE_DIR = os.getcwd()
RESULTS_DIR = os.path.join(BASE_DIR, "results")
LOGS_DIR = os.path.join(RESULTS_DIR, "logs")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
SAVE_MODEL = True
LOG_INTERV = 2048

# Some toggles for convenient
ALGORITHMS = ["ppo", "a2c"]
OVERWRITE = True
DETERMIN_EVAL = True
DEBUG = False
if DEBUG:
    TIMESTEPS = 10_000
    SEEDS = [0]
