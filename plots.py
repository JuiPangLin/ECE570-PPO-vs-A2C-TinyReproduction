import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os


def _align_and_average(dfs, col="ep_rew_mean", n_points=200):
    #interpolate all seeds onto a shared fixed grid so A2C's high log frequency (n_steps=5) doesnt produce 40k+ noisy points comparing to PPO's 100
    t_min = max(df["timesteps"].min() for df in dfs)
    t_max = min(df["timesteps"].max() for df in dfs)
    time_grid = np.linspace(t_min, t_max, n_points)

    interpolated_curves = []
    for df in dfs:
        interp = np.interp(time_grid, df["timesteps"], df[col].ffill().fillna(0))
        interpolated_curves.append(interp)

    interpolated_curves = np.array(interpolated_curves)
    return time_grid, interpolated_curves.mean(axis=0), interpolated_curves.std(axis=0)


def plot_learning_curves(dfs_ppo, dfs_a2c, env_name, save_path=None):
    #dfs_ppo and dfs_a2c are lists of dataframes, one per seed
    steps_ppo, mean_ppo, std_ppo = _align_and_average(dfs_ppo)
    steps_a2c, mean_a2c, std_a2c = _align_and_average(dfs_a2c)

    plt.figure(figsize=(8, 5))

    #steelblue for PPO, darkorange for A2C — consistent across all plots
    plt.plot(steps_ppo, mean_ppo, label="PPO", color="steelblue")
    plt.fill_between(steps_ppo, mean_ppo - std_ppo, mean_ppo + std_ppo, alpha=0.2, color="steelblue")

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
    #aggregate KL divergence and clip fraction across seeds
    steps_kl, mean_kl, std_kl = _align_and_average(dfs_ppo, col="approx_kl")
    steps_clip, mean_clip, std_clip = _align_and_average(dfs_ppo, col="clip_fraction")

    fig, ax1 = plt.subplots(figsize=(8, 5))

    ax1.plot(steps_kl, mean_kl, color="blue", label="Approx KL")
    ax1.fill_between(steps_kl, mean_kl - std_kl, mean_kl + std_kl, alpha=0.15, color="blue")
    ax1.set_ylabel("KL Divergence", color="blue")
    ax1.tick_params(axis="y", labelcolor="blue")

    #same y-axis for both KL and clip fraction in same graph: KL on left, clip fraction on right
    ax2 = ax1.twinx()
    ax2.plot(steps_clip, mean_clip, color="orange", label="Clip Fraction")
    ax2.fill_between(steps_clip, mean_clip - std_clip, mean_clip + std_clip, alpha=0.15, color="orange")
    ax2.set_ylabel("Clip Fraction", color="orange")
    ax2.tick_params(axis="y", labelcolor="orange")

    ax1.set_xlabel("Timesteps")
    plt.title(f"PPO Diagnostics on {env_name}")

    #combine legends from both axes into one
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    fig.tight_layout()
    plt.grid(True)

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()