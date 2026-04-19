import os
import pandas as pd
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

class TrainingCallback(BaseCallback):
  def __init__(self, log_interv = 1000, save_path = None, verbose = 0):
    super().__init__(verbose)
    self.log_interv = log_interv
    self.save_path = save_path
    self.records = []
    self.last_loggedstep = 0

  def _on_training_start(self) -> None:
    self.records = []
    self.last_loggedstep = 0

  def _safe_get(self, key):
      return self.logger.name_to_value.get(key, None)

  def _log_metrics(self):
    if len(self.model.ep_info_buffer) > 0:
        ep_rew_mean = np.mean([ep['r'] for ep in self.model.ep_info_buffer])
        ep_len_mean = np.mean([ep['l'] for ep in self.model.ep_info_buffer])
    else:
        ep_rew_mean = None
        ep_len_mean = None

    record = {
        "timesteps": self.num_timesteps,
        "ep_rew_mean": ep_rew_mean,
        "ep_len_mean": ep_len_mean,

        # PPO-specific (may be None for A2C)
        "approx_kl": self._safe_get("train/approx_kl"),
        "clip_fraction": self._safe_get("train/clip_fraction"),

        # General training metrics
        "entropy_loss": self._safe_get("train/entropy_loss"),
        "value_loss": self._safe_get("train/value_loss"),
        "loss": self._safe_get("train/loss"),
    }

    self.records.append(record)

  def _on_step(self) -> bool:
        return True

  def _on_rollout_end(self) -> None:
    self._log_metrics() 

  def _on_training_end(self) -> None:
    # log final point
    if len(self.records) == 0 or self.records[-1]["timesteps"] != self.num_timesteps:
        self._log_metrics()

    if self.save_path is not None:
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        df = pd.DataFrame(self.records)
        df.to_csv(self.save_path, index=False)

  def get_dataframe(self):
    return pd.DataFrame(self.records)