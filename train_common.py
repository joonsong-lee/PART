"""Helpers shared by train_overcooked.py and train_hanabi.py: config, checkpoints, the partner
population, the goals file, advantage estimation and metric logging."""
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
from orbax import checkpoint as ocp

from model import split_params

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------- config and output directory

def load_config(path):
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True)


def prepare_out_dir(out_dir, resume):
    if os.path.isdir(out_dir) and os.listdir(out_dir) and not resume:
        raise SystemExit(f'{out_dir} exists and is not empty; pass --resume to continue it')
    os.makedirs(out_dir, exist_ok=True)


# ---------------------------------------------------------------------------- orbax checkpoints

def make_manager(path, max_to_keep):
    os.makedirs(path, exist_ok=True)
    return ocp.CheckpointManager(os.path.abspath(path), options=ocp.CheckpointManagerOptions(max_to_keep=max_to_keep))


def save(mgr, step, params):
    mgr.save(step, args=ocp.args.StandardSave(params))
    mgr.wait_until_finished()


def restore_latest(path, ref_params):
    """Newest step under `path`, restored into the reference tree -> (step, params) or (None, None)."""
    if not os.path.isdir(path):
        return None, None
    mgr = ocp.CheckpointManager(os.path.abspath(path), options=ocp.CheckpointManagerOptions(create=False))
    step = mgr.latest_step()
    if step is None:
        return None, None
    ref = jax.tree.map(lambda x: x.value if hasattr(x, 'value') else x, ref_params)
    return step, mgr.restore(step, args=ocp.args.StandardRestore(ref))


# ---------------------------------------------------------------------------- partner population and goals

def load_partners(pool, ref_model, skip_untrained=False):
    """Every `<pool.dir>/agent_k/<level>/ac` checkpoint, agents in numeric order and levels in the
    configured order. This order is the partner index used everywhere else.
    `ref_model` is a network with the partners' architecture. With `skip_untrained`, a checkpoint
    of a level other than `initial` that is still at step 0 is skipped.
    -> (graphdef, rest, params stacked on a leading partner axis, keys `agent_k/<level>`)."""
    gd, ref_params, rest = split_params(ref_model)
    agents = sorted((d for d in os.listdir(pool['dir']) if d.startswith('agent_')),
                    key=lambda d: int(d.split('_')[1]))
    keys, params = [], []
    for a in agents:
        for lvl in pool['levels']:
            step, p = restore_latest(os.path.join(pool['dir'], a, lvl, 'ac'), ref_params)
            if step is None:
                continue
            if skip_untrained and step == 0 and lvl != 'initial':
                print(f'  skipped {a}/{lvl}: checkpoint at step 0')
                continue
            keys.append(f'{a}/{lvl}')
            params.append(p)
    assert keys, f'no partner checkpoints under {pool["dir"]}'
    print(f'Total partners loaded: {len(keys)}')
    return gd, rest, jax.tree.map(lambda *xs: jnp.stack(xs), *params), keys


def load_goals(path, keys, j_ref_default=None):
    """J_ref and J_goal of every partner, in `keys` order (numpy arrays)."""
    with open(path) as f:
        table = json.load(f)['partners']
    missing = [k for k in keys if k not in table]
    assert not missing, f'{len(missing)} partners have no entry in {path}, e.g. {missing[:5]}'
    j_ref = np.array([table[k].get('J_ref', j_ref_default) for k in keys], np.float32)
    j_goal = np.array([table[k]['J_goal'] for k in keys], np.float32)
    print(f'goals: J_ref {j_ref.min():.2f}..{j_ref.max():.2f}, J_goal {j_goal.min():.2f}..{j_goal.max():.2f}')
    return j_ref, j_goal


# ---------------------------------------------------------------------------- advantage estimation

def gae(reward, values, bootstrap, gamma, lam, done=None, unroll=1):
    """Generalised advantage estimation over (T, B) -> (advantages, value targets).
    `done` cuts the recursion at episode ends; without it the only boundary is the bootstrap value."""
    if done is None:
        done = jnp.zeros_like(reward)

    def step(carry, x):
        acc, next_value = carry
        value, r, d = x
        mask = 1.0 - d
        acc = r + gamma * next_value * mask - value + gamma * lam * mask * acc
        return (acc, value), acc
    _, adv = jax.lax.scan(step, (jnp.zeros_like(bootstrap), bootstrap), (values, reward, done),
                          reverse=True, unroll=unroll)
    return adv, adv + values


# ---------------------------------------------------------------------------- metric logging

class Logger:
    """Appends one JSON line per call to <out_dir>/metrics.jsonl; also logs to wandb when
    `logging.wandb_project` is set."""

    def __init__(self, cfg, out_dir, name):
        self._file = open(os.path.join(out_dir, 'metrics.jsonl'), 'a')
        self._wandb = None
        if cfg['logging']['wandb_project']:
            import wandb
            self._wandb = wandb
            wandb.init(project=cfg['logging']['wandb_project'], config=cfg, name=name)

    def log(self, record, step):
        self._file.write(json.dumps(dict(step=step, **record)) + '\n')
        self._file.flush()
        if self._wandb is not None:
            self._wandb.log(record, step=step)

    def close(self):
        self._file.close()
        if self._wandb is not None:
            self._wandb.finish()
