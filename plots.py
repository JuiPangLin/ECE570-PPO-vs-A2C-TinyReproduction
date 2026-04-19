import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os


def _aggregate_seeds(dfs, col="ep_rew_mean", n_points=200):
    # use a fixed evenly-spaced grid so A2C's high log frequency (n_steps=5)
    # doesn't produce 40k-100k noisy points that ruin the plot
    t_min = max(df["timesteps"].min() for df in dfs)
    t_max = min(df["timesteps"].max() for df in dfs)
    grid = np.linspace(t_min, t_max, n_points)

    aligned = []
    for df in dfs:
        interp = np.interp(grid, df["timesteps"], df[col].ffill().fillna(0))
        aligned.append(interp)
    aligned = np.array(aligned)
    return grid, aligned.mean(axis=0), aligned.std(axis=0)


def plot_learning_curves(dfs_ppo, dfs_a2c, env_name, save_path=None):
    # dfs_ppo and dfs_a2c are lists of dataframes, one per seed
    steps_ppo, mean_ppo, std_ppo = _aggregate_seeds(dfs_ppo)
    steps_a2c, mean_a2c, std_a2c = _aggregate_seeds(dfs_a2c)

    plt.figure(figsize=(8, 5))

    plt.plot(steps_ppo, mean_ppo, label="PPO", color="steelblue")
    plt.fill_between(steps_ppo, mean_ppo - std_ppo, mean_ppo + std_ppo, alpha=0.2, color="steelblue")  # shaded std band

    plt.plot(steps_a2c, mean_a2c, label="A2C", color="darkorange")
    plt.fill_between(steps_a2c, mean_a2c - std_a2c, mean_a2c + std_a2c, alpha=0.2, color="darkorange")

    plt.xlabel("Timesteps")
    plt.ylabel("Episode Reward Mean")
    plt.title(f"PPO vs A2C Learning Curve on {env_name}")
    plt.legend()
    plt.grid(True)

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_ppo_diagnostics(dfs_ppo, env_name, save_path=None):
    # aggregate kl and clip fraction across seeds
    steps_kl, mean_kl, std_kl = _aggregate_seeds(dfs_ppo, col="approx_kl")
    steps_clip, mean_clip, std_clip = _aggregate_seeds(dfs_ppo, col="clip_fraction")

    fig, ax1 = plt.subplots(figsize=(8, 5))

    ax1.plot(steps_kl, mean_kl, color="blue", label="Approx KL")
    ax1.fill_between(steps_kl, mean_kl - std_kl, mean_kl + std_kl, alpha=0.15, color="blue")
    ax1.set_ylabel("KL Divergence", color="blue")
    ax1.tick_params(axis="y", labelcolor="blue")

    ax2 = ax1.twinx()
    ax2.plot(steps_clip, mean_clip, color="orange", label="Clip Fraction")
    ax2.fill_between(steps_clip, mean_clip - std_clip, mean_clip + std_clip, alpha=0.15, color="orange")
    ax2.set_ylabel("Clip Fraction", color="orange")
    ax2.tick_params(axis="y", labelcolor="orange")

    ax1.set_xlabel("Timesteps")
    plt.title(f"PPO Diagnostics on {env_name}")

    # combine legends from both axes
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    fig.tight_layout()
    plt.grid(True)

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()
