import os
import pandas as pd
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

class MetricsLogger(BaseCallback):
    def __init__(self, log_freq=1000, save_path=None, verbose=0):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.save_path = save_path
        self.training_history = []
        self.prev_log_step = 0

    def _on_training_start(self) -> None:
        self.training_history = []
        self.prev_log_step = 0

    def _fetch_metric(self, key):
        #this helps safely pull a value from SB3's internal logger, returns None if not available
        return self.logger.name_to_value.get(key, None)

    def _record_step(self):
        #this reads episode stats from SB3's rolling buffer if episodes have completed
        if len(self.model.ep_info_buffer) > 0:
            ep_rew_mean = np.mean([ep['r'] for ep in self.model.ep_info_buffer])
            ep_len_mean = np.mean([ep['l'] for ep in self.model.ep_info_buffer])
        else:
            ep_rew_mean = None
            ep_len_mean = None

        entry = {
            "timesteps": self.num_timesteps,
            "ep_rew_mean": ep_rew_mean,
            "ep_len_mean": ep_len_mean,

            #PPO-specific metrics — will be None for A2C since it has no clipping
            "approx_kl": self._fetch_metric("train/approx_kl"),
            "clip_fraction": self._fetch_metric("train/clip_fraction"),

            #shared training metrics
            "entropy_loss": self._fetch_metric("train/entropy_loss"),
            "value_loss": self._fetch_metric("train/value_loss"),
            "loss": self._fetch_metric("train/loss"),
        }

        self.training_history.append(entry)

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        #this fires after every rollout — this is when SB3 has fresh metrics available
        self._record_step()

    def _on_training_end(self) -> None:
        #make sure the final timestep is always captured
        if len(self.training_history) == 0 or self.training_history[-1]["timesteps"] != self.num_timesteps:
            self._record_step()

        if self.save_path is not None:
            os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
            df = pd.DataFrame(self.training_history)
            df.to_csv(self.save_path, index=False)

    def get_log_dataframe(self):
        return pd.DataFrame(self.training_history)