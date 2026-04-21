import os

ENV_LIST = ["CartPole-v1", "LunarLander-v3", "Acrobot-v1"] #all three environments used in this project.
DEFAULT_ENV = "CartPole-v1"
NUM_EVAL_EPISODES = 10
SEEDS = [0, 1, 2]

#LunarLander needs more steps to converge than the other two because the shaped reward takes longer to guide the agentto a stable landing policy
ENV_TIMESTEPS = {
    "CartPole-v1": 200_000,
    "LunarLander-v3": 500_000,
    "Acrobot-v1": 200_000,
}

#PPO hyperparameters
#used multi-epoch updates which would reduce gradient variance
ppo_params = {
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

#A2C hyperparameters (I used short rollout (n = 5))
#higher learning rate for smaller batch signal
a2c_params = {
    "learning_rate": 7e-4,
    "n_steps": 5,
    "gamma": 0.99,
    "gae_lambda": 1.0,
    "ent_coef": 0.0,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
}

#output and save
BASE_DIR = os.getcwd()
RESULTS_DIR = os.path.join(BASE_DIR, "results")
LOGS_DIR = os.path.join(RESULTS_DIR, "logs")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
SAVE_MODEL = True
log_freq = 2048 #this will log every rollout for PPO

#Some toggles for convenient (run controls)
ALGORITHMS = ["ppo", "a2c"]
OVERWRITE = True
DETERMIN_EVAL = True
DEBUG = False
if DEBUG:
    ENV_TIMESTEPS = {k: 10_000 for k in ENV_LIST}
    SEEDS = [0]
