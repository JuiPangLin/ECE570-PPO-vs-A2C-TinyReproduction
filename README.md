# ECE570-PPO-vs-A2C-TinyReproduction
# PPO vs A2C: A TinyReproduction Study on Classic Control Environments

ECE 57000 Course Project — Track 1: TinyReproductions
Purdue University, Spring 2026

Reproduces the core claims of Schulman et al. (2017) by comparing PPO against A2C across
three Gymnasium environments: CartPole-v1, LunarLander-v3, and Acrobot-v1. Training curves
are averaged over 3 random seeds with shaded standard deviation bands.

---

## Code Structure

```
├── main.ipynb     # top-level notebook: mounts Drive, runs training, eval, and plots
├── configs.py     # all hyperparameters, environment names, paths, and toggles
├── train.py       # train_ppo() and train_a2c() — environment setup and training loops
├── callbacks.py   # TrainingCallback — logs reward, KL divergence, clip fraction per rollout
├── evaluate.py    # evaluate_model() — runs trained model for N episodes and saves CSV
├── plots.py       # plot_learning_curves() and plot_ppo_diagnostics() — multi-seed figures
└── README.md
```

Results are written to `results/` at runtime (not included in this repository):

```
results/
├── eval_results.csv                          # final mean/std reward per algo per env
├── figures/<env>/learning_curves.png         # PPO vs A2C reward curves with std shading
├── figures/<env>/ppo_diagnostics.png         # KL divergence and clip fraction over time
├── logs/<algo>/<env>/train_metrics_seed*.csv # per-rollout training metrics per seed
└── models/<algo>/<env>/                      # saved model checkpoints
```

---

## Dependencies

Python 3.10+ is recommended. Install all dependencies with:

```bash
pip install stable-baselines3[extra] gymnasium shimmy pandas matplotlib swig
pip install gymnasium[box2d]
```

`swig` **must** be installed before `gymnasium[box2d]` — LunarLander-v3 depends on Box2D
and will fail with a `DependencyNotInstalled` error if this order is not followed.

**No datasets or pretrained models need to be downloaded.** All three Gymnasium environments
(CartPole-v1, LunarLander-v3, Acrobot-v1) are created on the fly at runtime. Gymnasium
automatically downloads environment assets the first time an environment is instantiated.

---

## Instructions to Run

### Google Colab

1. Upload all `.py` files and `main.ipynb` to a folder in Google Drive
2. Open `main.ipynb` in Colab
3. In **Cell 3 (Configuration)**, set `PROJECT_PATH` to your Drive folder:
   ```python
   PROJECT_PATH = '/content/drive/MyDrive/your_folder_here'
   ```
4. Run all cells from top to bottom

Cell 1 installs dependencies. Cell 2 is a markdown instruction. Cell 3 is the only line
you need to edit. Cell 4 mounts Drive and imports everything. Cells 5–7 run training,
evaluation, and plotting.

Expected runtime on a standard Colab CPU: approximately 2–3 hours total.

### Debug / Quick Test

To verify the pipeline runs end to end without waiting hours, set `DEBUG = True` on line 53
of `configs.py`. This caps training at 10,000 timesteps and uses only seed 0:

```python
# configs.py line 53
DEBUG = True
```

---

## Reproducing Results

All random seeds are fixed globally before each training run. Seeds used: `[0, 1, 2]`.
Minor floating point differences across machines are expected but learning curve trends
should be consistent.

To change environments or seeds, edit `configs.py` lines 3 and 6:
(But according to different environments, there might be extra libraries to install)
```python
ENVS  = ["CartPole-v1", "LunarLander-v3", "Acrobot-v1"]  # line 3
SEEDS = [0, 1, 2]                                          # line 6
```

To change per-environment training length, edit `configs.py` lines 9–13:

```python
ENV_TIMESTEPS = {
    "CartPole-v1":    200_000,
    "LunarLander-v3": 500_000,
    "Acrobot-v1":     200_000,
}
```

---

## Code Authorship

### Files written entirely by me

All six source files were written from scratch for this project. No code was copied from
external repositories. The only prior code used is the Stable-Baselines3 library itself,
which is called as an external dependency (not copied in).

### `configs.py` — written from scratch (all 57 lines)

All hyperparameters, environment names, path configuration, and debug toggles were chosen
and written by me. Values follow the defaults recommended in the PPO paper (Schulman et al.,
2017) and the Stable-Baselines3 documentation.

### `callbacks.py` — written from scratch, adapts SB3 interface

The `TrainingCallback` class inherits from `stable_baselines3.common.callbacks.BaseCallback`,
which defines the method signatures (`_on_step`, `_on_rollout_end`, etc.) that must be
implemented. The class structure follows the SB3 callback interface convention. All logging
logic — reading from `self.model.ep_info_buffer`, recording KL divergence, clip fraction,
value loss, and saving to CSV — was written by me.

### `train.py` — written from scratch (all 147 lines)

`set_seed()` (lines 14–20), `make_env()` (lines 23–34), `build_ppo()` (lines 37–45),
`build_a2c()` (lines 48–56), `train_ppo()` (lines 59–101), and `train_a2c()` (lines 104–146)
were all written by me. The `timesteps` parameter on lines 59 and 104 and the per-env
lookup on lines 64–65 and 109–110 were added during the project to support different
training budgets per environment.

### `evaluate.py` — written from scratch

The evaluation loop (`evaluate_model`) and CSV saving (`save_eval_results`) were written
by me. The loop manually steps through the environment using `model.predict()` from SB3.

### `plots.py` — written from scratch (all 80 lines)

`_aggregate_seeds()` (lines 7–19) was written by me. The fixed 200-point interpolation
grid (lines 10–12) was specifically designed to handle A2C's high log frequency
(`n_steps=5` produces ~40,000 log points vs PPO's ~97), which would otherwise render as
a solid noisy block. Plotting for the result, `plot_learning_curves()` (lines 22–44) and `plot_ppo_diagnostics()`
(lines 47–79) were also written by me.

### `main.ipynb` — written from scratch (7 cells)

The main notebook was written by me. Cell structure:
- **Cell 1**: dependency installation
- **Cell 2**: markdown instructions for configuration
- **Cell 3**: single `PROJECT_PATH` variable — the only line you need to edit to point to their Drive folder
- **Cell 4**: Drive mount, imports, and directory setup
- **Cell 5**: training loop across all environments and seeds
- **Cell 6**: evaluation loop and CSV saving
- **Cell 7**: figure generation

### External libraries used (called as dependencies)

- **stable-baselines3** (Raffin et al., 2021): provides the `PPO` and `A2C` algorithm
  implementations, `MlpPolicy` network architecture, `Monitor` wrapper, and
  `BaseCallback` interface. The algorithm internals (clipped surrogate objective, GAE
  computation, actor-critic network) are entirely from this library.
- **gymnasium** (Towers et al., 2024): provides CartPole-v1, LunarLander-v3, and Acrobot-v1.
- **numpy, pandas, matplotlib, torch**: standard scientific Python libraries.

---

## References

- Schulman et al. (2017). *Proximal Policy Optimization Algorithms.* arXiv:1707.06347
- Raffin et al. (2021). *Stable-Baselines3: Reliable Reinforcement Learning Implementations.* JMLR 22(268).
- Towers et al. (2024). *Gymnasium: A Standard Interface for Reinforcement Learning Environments.* NeurIPS 2024.
