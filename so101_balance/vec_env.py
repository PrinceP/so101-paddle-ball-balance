"""Parallel PaddleBalanceEnvs for skrl.

n_workers processes each step envs_per_worker envs per pipe message (an env step is
only ~0.15 ms, so one message per env would cost more than the physics). Finished
envs are reset inside the worker. Batching scheme from zecice/so101-pingpong-balance.
"""
from __future__ import annotations

import multiprocessing as mp
from collections import deque

import numpy as np
import torch
from skrl.envs.wrappers.torch.base import Wrapper


def _worker(conn, env_kwargs, seeds):
    from so101_balance.env import PaddleBalanceEnv

    envs = [PaddleBalanceEnv(light=True, **env_kwargs) for _ in seeds]
    ret = np.zeros(len(envs))
    length = np.zeros(len(envs), int)
    obs0 = np.stack([e.reset(seed=s)[0] for e, s in zip(envs, seeds)])
    while True:
        cmd, data = conn.recv()
        if cmd == "reset":
            conn.send(obs0)
        elif cmd == "step":
            obs, rew, term, trunc, eps = [], [], [], [], []
            for i, (e, a) in enumerate(zip(envs, data)):
                o, r, te, tr, info = e.step(a)
                ret[i] += r
                length[i] += 1
                if te or tr:
                    eps.append(dict(ret=ret[i], length=int(length[i]), success=bool(info["is_success"])))
                    ret[i], length[i] = 0.0, 0
                    o, _ = e.reset()
                obs.append(o); rew.append(r); term.append(te); trunc.append(tr)
            conn.send((np.stack(obs), np.array(rew, np.float32), np.array(term), np.array(trunc), eps))
        elif cmd == "close":
            conn.close()
            return


class VecPaddleEnv:
    def __init__(self, n_workers: int = 8, envs_per_worker: int = 4, seed: int = 0, **env_kwargs):
        from so101_balance.env import PaddleBalanceEnv

        probe = PaddleBalanceEnv(light=True, **env_kwargs)
        self.observation_space, self.action_space = probe.observation_space, probe.action_space
        probe.close()

        ctx = mp.get_context("spawn")
        self.num_envs = n_workers * envs_per_worker
        self.per = envs_per_worker
        self.conns, self.procs = [], []
        for w in range(n_workers):
            parent, child = ctx.Pipe()
            seeds = [seed + w * envs_per_worker + k for k in range(envs_per_worker)]
            p = ctx.Process(target=_worker, args=(child, env_kwargs, seeds), daemon=True)
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)
        self.recent = deque(maxlen=200)  # stats of the last finished episodes
        self.total_steps = 0

    def reset(self):
        for c in self.conns:
            c.send(("reset", None))
        return np.concatenate([c.recv() for c in self.conns])

    def step(self, actions):
        actions = np.asarray(actions, np.float32).reshape(self.num_envs, -1)
        for i, c in enumerate(self.conns):  # send all first, so workers run in parallel
            c.send(("step", actions[i * self.per : (i + 1) * self.per]))
        out = [c.recv() for c in self.conns]
        obs, rew, term, trunc = (np.concatenate([o[k] for o in out]) for k in range(4))
        for o in out:
            self.recent.extend(o[4])
        self.total_steps += self.num_envs
        return obs, rew, term, trunc

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)


class SkrlVecEnv(Wrapper):
    """Adapter exposing VecPaddleEnv through skrl's torch environment interface."""

    def __init__(self, env: VecPaddleEnv, device: str = "cpu"):
        super().__init__(env)
        self._device = torch.device(device)
        self._obs = None

    def _t(self, x, dtype):
        return torch.as_tensor(x, dtype=dtype, device=self._device).view(self._env.num_envs, -1)

    def reset(self):
        if self._obs is None:  # envs auto-reset afterwards
            self._obs = self._t(self._env.reset(), torch.float32)
        return self._obs, {}

    def step(self, actions):
        obs, rew, term, trunc = self._env.step(actions.detach().cpu().numpy())
        self._obs = self._t(obs, torch.float32)
        info = {}
        if self._env.recent:
            r = self._env.recent
            info["episode"] = {
                "success_rate": torch.tensor(float(np.mean([e["success"] for e in r]))),
                "length_s": torch.tensor(float(np.mean([e["length"] for e in r])) / 50.0),
                "return": torch.tensor(float(np.mean([e["ret"] for e in r]))),
            }
        return self._obs, self._t(rew, torch.float32), self._t(term, torch.bool), self._t(trunc, torch.bool), info

    def state(self):
        return None

    def render(self, *args, **kwargs):
        return None

    def close(self):
        self._env.close()

    @property
    def num_envs(self):
        return self._env.num_envs

    @property
    def observation_space(self):
        return self._env.observation_space

    @property
    def action_space(self):
        return self._env.action_space
