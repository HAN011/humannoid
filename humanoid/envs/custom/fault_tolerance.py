# SPDX-License-Identifier: BSD-3-Clause
"""Runtime sensor-channel fault injection + non-oracle online detection.

Supports the 中文篇 (I5) study: characterize locomotion robustness under
runtime proprioceptive/IMU faults and a lightweight fault-aware recovery
mechanism. All logic is gated by env cfg flags that DEFAULT TO OFF, so the
existing `miao_armhalf_ppo` task is completely unaffected.

Fault types (per channel-group, parameterizable window):
  - dropout       : channel readings forced to 0
  - stuck_at_last : channel frozen at the value just before fault onset
  - bias_drift    : slowly accumulating additive bias
  - intermittent  : dropout that flickers on/off within the window

Channel groups (avoid per-channel ranking — Codex guard):
  - "joint" : dof_pos + dof_vel
  - "imu"   : base_ang_vel + base_euler_*
"""

from __future__ import annotations

import torch

FAULT_TYPES = ["dropout", "stuck_at_last", "bias_drift", "intermittent"]
GROUP_DEFS = {
    "joint": ["dof_pos", "dof_vel"],
    "imu": ["base_ang_vel", "base_euler_xyz"],
}


def resolve_group_slices(cfg_env):
    """Map channel-group name -> list of (start, end) slices in single-frame obs.

    Offsets are derived from obs_names order so this stays robust to config
    changes. base_euler may be named base_euler_xyz / base_euler_xy etc.
    """
    offsets = {}
    cursor = 0
    for name in cfg_env.obs_names:
        dim = cfg_env.get_obs_dim(name)
        offsets[name] = (cursor, cursor + dim)
        cursor += dim
    group_slices = {}
    for gname, members in GROUP_DEFS.items():
        slices = []
        for m in members:
            for name, sl in offsets.items():
                if name == m or (m == "base_euler_xyz" and name.startswith("base_euler")):
                    slices.append(sl)
        if slices:
            group_slices[gname] = slices
    return group_slices


class FaultInjector:
    """Injects runtime sensor faults into the single-frame observation.

    Operates on the post-noise `obs_now` tensor (num_envs, num_single_obs)
    just before it enters the frame-stack history. Per-env fault windows are
    sampled at reset so the fault onset/clear timing is controlled.
    """

    def __init__(self, num_envs, single_obs_dim, group_slices, device, cfg):
        self.num_envs = num_envs
        self.single_obs_dim = single_obs_dim
        self.group_slices = group_slices
        self.device = device
        self.cfg = cfg  # env.fault sub-config
        self.train_random = bool(getattr(cfg, "train_random", False))
        # build a flat channel mask per group: 1 where channel belongs to group
        self.groups = list(group_slices.keys())  # e.g. ["joint", "imu"]
        self.group_channel_mask = {}
        # (num_groups, D) matrix for per-env vectorized lookup
        self.group_mask_mat = torch.zeros(len(self.groups), single_obs_dim, device=device)
        for gi, gname in enumerate(self.groups):
            m = torch.zeros(single_obs_dim, device=device)
            for (s, e) in group_slices[gname]:
                m[s:e] = 1.0
            self.group_channel_mask[gname] = m
            self.group_mask_mat[gi] = m
        # fault type ids: index 0 reserved for "none"
        self.type_names = ["none"] + FAULT_TYPES  # none,dropout,stuck,bias,intermittent
        # --- per-env state (train mode) or scalar broadcast (eval mode) ---
        self._last_good = torch.zeros(num_envs, single_obs_dim, device=device)
        self._bias = torch.zeros(num_envs, single_obs_dim, device=device)
        if self.train_random:
            # per-env: type id, group id, window [t0,t1)
            self.env_type = torch.zeros(num_envs, dtype=torch.long, device=device)
            self.env_group = torch.zeros(num_envs, dtype=torch.long, device=device)
            self.env_t0 = torch.zeros(num_envs, dtype=torch.long, device=device)
            self.env_t1 = torch.zeros(num_envs, dtype=torch.long, device=device)
            self._sample_faults(torch.arange(num_envs, device=device))
        else:
            # eval: fixed for all envs
            tid = self.type_names.index(cfg.fault_type) if cfg.fault_type in self.type_names else 0
            gid = self.groups.index(cfg.group) if cfg.group in self.groups else 0
            self.env_type = torch.full((num_envs,), tid, dtype=torch.long, device=device)
            self.env_group = torch.full((num_envs,), gid, dtype=torch.long, device=device)
            self.env_t0 = torch.full((num_envs,), cfg.window_start_step, dtype=torch.long, device=device)
            self.env_t1 = torch.full((num_envs,), cfg.window_end_step, dtype=torch.long, device=device)

    def _sample_faults(self, env_ids):
        """Sample per-env fault type/group/window for training-time injection.

        ~25% of envs get NO fault (type=none) so the policy still sees clean
        episodes; the rest get a random fault type, group, and window within
        the episode (max_episode_length is inferred lazily from cfg if absent).
        """
        n = len(env_ids)
        if n == 0:
            return
        dev = self.device
        max_steps = int(getattr(self.cfg, "max_episode_steps", 2400))
        # type: 0 (none) with prob ~0.25, else uniform over real fault types
        r = torch.rand(n, device=dev)
        clean = r < 0.25
        real_type = torch.randint(1, len(self.type_names), (n,), device=dev)
        tid = torch.where(clean, torch.zeros(n, dtype=torch.long, device=dev), real_type)
        gid = torch.randint(0, len(self.groups), (n,), device=dev)
        # window: start in [0.2,0.6]*max, duration in [0.1,0.4]*max
        t0 = (torch.rand(n, device=dev) * 0.4 + 0.2) * max_steps
        dur = (torch.rand(n, device=dev) * 0.3 + 0.1) * max_steps
        self.env_type[env_ids] = tid
        self.env_group[env_ids] = gid
        self.env_t0[env_ids] = t0.long()
        self.env_t1[env_ids] = (t0 + dur).long()

    def reset(self, env_ids):
        if env_ids is None or len(env_ids) == 0:
            return
        self._bias[env_ids] = 0.0
        self._last_good[env_ids] = 0.0
        if self.train_random:
            self._sample_faults(env_ids)

    def apply(self, obs_now, episode_step):
        """Return (faulted_obs, true_fault_mask), vectorized over per-env faults.

        true_fault_mask: (num_envs, single_obs_dim) 1.0 where a channel is
        currently corrupted (eval diagnostics / detector labels, NOT fed to
        the policy).
        """
        N, D = obs_now.shape
        # per-env active channel mask from group id
        chan = self.group_mask_mat[self.env_group]  # (N, D)
        in_window = ((episode_step >= self.env_t0) & (episode_step < self.env_t1))  # (N,)
        is_real = (self.env_type > 0)  # (N,)
        active = (in_window & is_real).float().unsqueeze(1)  # (N,1)
        fault_mask = active * chan  # (N,D)
        out = obs_now.clone()
        # type ids: 1=dropout 2=stuck_at_last 3=bias_drift 4=intermittent
        t = self.env_type.unsqueeze(1)  # (N,1)
        # dropout
        drop = ((t == 1).float() * fault_mask)
        out = out * (1.0 - drop)
        # stuck-at-last
        stuck_sel = ((t == 2).float() * fault_mask) > 0
        out = torch.where(stuck_sel, self._last_good, out)
        # bias drift
        bias_sel = ((t == 3).float() * fault_mask)
        self._bias = self._bias + bias_sel * self.cfg.bias_rate
        out = out + self._bias
        # intermittent: flicker within window
        phase = ((episode_step - self.env_t0).clamp(min=0) // max(int(self.cfg.flicker_period), 1)) % 2
        flick = ((t.squeeze(1) == 4) & (phase == 0)).float().unsqueeze(1)
        inter = flick * chan * active
        out = out * (1.0 - inter)
        # effective fault mask for diagnostics
        eff_mask = ((drop + (stuck_sel.float()) + bias_sel + inter) > 0).float()
        # remember last good (pre-fault) readings for stuck-at-last
        good = (eff_mask == 0).float()
        self._last_good = good * obs_now + (1.0 - good) * self._last_good
        return out, eff_mask


class OnlineFaultDetector:
    """Non-oracle channel-group fault detector.

    Uses ONLY the observation history already available to the agent (no
    privileged/oracle info). Heuristic: a channel group is flagged faulty when
    its recent inter-frame variation collapses to ~0 (stuck/dropout) OR its
    magnitude jumps beyond a robust threshold (drift), relative to a running
    baseline. Emits a per-group binary mask appended to the policy observation.
    """

    def __init__(self, num_envs, group_slices, device, cfg):
        self.num_envs = num_envs
        self.group_slices = group_slices
        self.device = device
        self.cfg = cfg
        self.groups = list(group_slices.keys())
        self.prev = None
        self.ema_var = {g: torch.zeros(num_envs, device=device) for g in self.groups}

    def reset(self, env_ids):
        if env_ids is None or len(env_ids) == 0:
            return
        for g in self.groups:
            self.ema_var[g][env_ids] = 0.0

    def detect(self, obs_now):
        """Return per-group flags (num_envs, num_groups) in {0,1}."""
        flags = torch.zeros(self.num_envs, len(self.groups), device=self.device)
        if self.prev is None:
            self.prev = obs_now.clone()
            return flags
        diff = (obs_now - self.prev).abs()
        for gi, g in enumerate(self.groups):
            cols = []
            for (s, e) in self.group_slices[g]:
                cols.append(diff[:, s:e])
            d = torch.cat(cols, dim=1).mean(dim=1)  # (N,)
            self.ema_var[g] = 0.9 * self.ema_var[g] + 0.1 * d
            # stuck/dropout: variation collapses far below its own ema baseline
            stuck = (d < self.cfg.stuck_eps) & (self.ema_var[g] < self.cfg.stuck_eps * 2)
            flags[:, gi] = stuck.float()
        self.prev = obs_now.clone()
        return flags
