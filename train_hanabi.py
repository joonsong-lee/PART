"""Adaptive per-partner maximum-entropy ego on Hanabi (JaxMARL, 2 players).

    python train_hanabi.py --seed 42 --out_dir runs/hanabi_seed42

Each iteration steps every environment `num_steps` times, each against one frozen partner drawn
uniformly from the pool, then does one PPO update. Every partner i has its own temperature alpha_i
and its own entropy target, which falls from the cap to 0 as the ego's score with that partner rises
from J_ref_i to J_goal_i. Entropy is measured relative to ln(number of legal actions), on the
steps where the ego is the acting player.

Writes <out_dir>/best_model/ac (best windowed training return), snapshots/ac (periodic, used by
--resume), maxent_state.npz, metrics.jsonl and run.json.
"""
import argparse
import json
import os
import time

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxmarl import make

from model import ActorCritic, ActorCriticMaxEnt, split_params
from train_common import (HERE, Logger, gae, load_config, load_goals, load_partners, make_manager, prepare_out_dir,
                          restore_latest, save)


# ---------------------------------------------------------------------------- legal-action masking

def masked_logits(logits, legal):
    return logits - (1.0 - legal) * 1e10


def relative_entropy(logits, legal):
    """Raw logits + legal mask -> (H(pi) / ln|legal| in [0, 1], acting mask). The seat that is not
    to move has exactly one legal action (the no-op): it is not acting and its entropy is 0."""
    n_legal = legal.sum(-1)
    acting = n_legal > 1.5
    logp = jax.nn.log_softmax(masked_logits(logits, legal), axis=-1)
    h = -jnp.sum(jnp.where(legal > 0, jnp.exp(logp) * logp, 0.0), axis=-1)
    return jnp.where(acting, h / jnp.log(jnp.maximum(n_legal, 2.0)), 0.0), acting.astype(jnp.float32)


def masked_mean(x, mask):
    return (x * mask).sum() / jnp.maximum(mask.sum(), 1.0)



def train(cfg, seed, out_dir, resume):
    m, ppo, me, tr = cfg['model'], cfg['ppo'], cfg['maxent'], cfg['train']
    B, T, num_minibatches = tr['batch_size'], tr['num_steps'], ppo['num_minibatches']
    assert B % 2 == 0 and B % num_minibatches == 0, (B, num_minibatches)
    cap = me['target_cap']

    env = make('hanabi')
    a0, a1 = env.agents
    obs_dim = int(np.prod(env.observation_space(a0).shape))
    action_dim = int(env.action_space(a0).n)
    print(f'Hanabi: obs {obs_dim}, actions {action_dim}')

    pw = cfg['pool']['model']['width']
    partner_ref = ActorCritic((obs_dim,), [], pw, action_dim, nnx.Rngs(0), use_pre_rnn_proj=False, use_rnn=False,
                              mlp_layers=[pw])
    partner_gd, partner_rest, partner_params, keys = load_partners(cfg['pool'], partner_ref, skip_untrained=True)
    N = len(keys)
    j_ref, j_goal = load_goals(cfg['pool']['goals'], keys, me['j_ref'])
    levels = list(cfg['pool']['levels'])
    level_of = np.array([k.split('/')[1] for k in keys])
    level_onehot = jnp.asarray((np.array(levels)[:, None] == level_of[None, :]).astype(np.float32))    # (levels, N)

    # Levels in `zero_target_levels` get entropy target 0 and a fixed alpha (not learned).
    regulated = jnp.asarray(~np.isin(level_of, list(me['zero_target_levels'] or [])))
    # Critic one-hot: one slot per partner, except that each level in `collapse_levels` shares one slot.
    collapse = list(me['collapse_levels'] or [])
    crit_idx, width = np.zeros(N, np.int32), 0
    for i, lvl in enumerate(level_of):
        if lvl not in collapse:
            crit_idx[i] = width
            width += 1
    for lvl in collapse:
        crit_idx[level_of == lvl] = width
        width += 1
    crit_idx = jnp.asarray(crit_idx)
    print(f'critic one-hot width {width} ({N} partners' + (f', collapsed levels {collapse})' if collapse else ')'))
    j_ref, j_goal = jnp.asarray(j_ref), jnp.asarray(j_goal)
    with open(os.path.join(out_dir, 'run.json'), 'w') as f:
        json.dump(dict(config=cfg, seed=seed, num_partners=N, critic_onehot_width=width, partner_keys=keys), f, indent=2)

    model = ActorCriticMaxEnt((obs_dim,), [], m['lstm_dim'], action_dim, nnx.Rngs(seed), num_partners=width,
                              use_pre_rnn_proj=m['pre_rnn_proj'], use_gru=True, mlp_layers=[m['width']])
    opt = optax.chain(optax.clip_by_global_norm(ppo['max_grad_norm']), optax.adam(ppo['learning_rate'], eps=ppo['eps']))
    alpha_opt = optax.adam(me['alpha_lr'])
    log_alpha = jnp.full((N,), np.log(me['alpha_init']), jnp.float32)
    sig_ema = jnp.zeros((N,), jnp.float32) + j_ref      # return estimate per partner, started at the floor

    snap_dir, best_dir = os.path.join(out_dir, 'snapshots', 'ac'), os.path.join(out_dir, 'best_model', 'ac')
    state_file = os.path.join(out_dir, 'maxent_state.npz')
    start_iter, best_return = 0, -1e9
    if resume:
        latest, restored = restore_latest(snap_dir, split_params(model)[1])
        if latest is not None:
            nnx.update(model, restored)
            z = np.load(state_file)
            log_alpha, sig_ema, best_return = jnp.asarray(z['log_alpha']), jnp.asarray(z['sig_ema']), float(z['best_ret'])
            start_iter = latest
            print(f'Resumed from iteration {latest}')
    snap_mgr, best_mgr = make_manager(snap_dir, tr['keep_snapshots']), make_manager(best_dir, 1)

    init_carry = ActorCriticMaxEnt.initialize_carry(B, m['lstm_dim'], use_gru=True)
    mb_size = B // num_minibatches
    mb_carry = ActorCriticMaxEnt.initialize_carry(mb_size, m['lstm_dim'], use_gru=True)

    # the ego sits in seat a0 in the first half of the environments and in a1 in the rest
    ego_is_0 = jnp.arange(B) < B // 2

    def ego_and_partner(d):
        """Per-seat dict of (B, ...) arrays -> (ego's rows, partner's rows)."""
        mask = ego_is_0.reshape((B,) + (1,) * (d[a0].ndim - 1))
        return jnp.where(mask, d[a0], d[a1]), jnp.where(mask, d[a1], d[a0])

    @nnx.vmap(in_axes=(nnx.StateAxes({nnx.Param: 0, nnx.RngState: None}), 0), out_axes=0)
    def partner_forward(partner, obs):
        """One partner per environment: stacked params on axis 0."""
        _, logits, _ = partner((), obs[None, None].astype(jnp.float32))
        return logits[0, 0]

    def iteration(model, opt_state, log_alpha, alpha_state, sig_ema, rng):
        # ---- rollout: one partner per environment, uniform, fixed for the iteration ----
        rng, pick_rng = jax.random.split(rng)
        p_idx = jax.random.randint(pick_rng, (B,), 0, N)
        partner = nnx.merge(partner_gd, jax.tree.map(lambda x: x[p_idx], partner_params), partner_rest)
        c_idx = crit_idx[p_idx]
        alphas = jnp.where(regulated, jax.lax.stop_gradient(jnp.exp(log_alpha)), me['zero_target_alpha'])[p_idx]

        def env_step(runner, _):
            state, obs_d, carry, ep_return, rng = runner
            obs, p_obs = ego_and_partner(obs_d)
            legal, p_legal = ego_and_partner(jax.vmap(env.get_legal_moves)(state))
            rng, e_rng, p_rng, s_rng = jax.random.split(rng, 4)
            carry, raw, v_task, v_ent = model(carry, obs[None].astype(jnp.float32), c_idx[None])
            logits = masked_logits(raw[0], legal)
            act = jax.random.categorical(e_rng, logits)
            log_prob = jnp.take_along_axis(jax.nn.log_softmax(logits), act[..., None], axis=-1).squeeze(-1)
            h_rel, acting = relative_entropy(raw[0], legal)
            p_act = jax.random.categorical(p_rng, masked_logits(partner_forward(partner, p_obs), p_legal))
            obs_d, state, rew_d, done_d, _ = jax.vmap(env.step)(
                jax.random.split(s_rng, B), state,
                {a0: jnp.where(ego_is_0, act, p_act), a1: jnp.where(ego_is_0, p_act, act)})
            reward, done = rew_d[a0], done_d['__all__'].astype(jnp.float32)       # one shared team score
            ep_return = ep_return + reward
            tr_ = dict(obs=obs, legal=legal, action=act, log_prob=log_prob, values=v_task[0], values_ent=v_ent[0],
                       h_rel=h_rel, acting=acting, reward=reward, done=done,
                       finished_return=ep_return * done)                         # the score of an episode, at its last step
            return (state, obs_d, carry, ep_return * (1.0 - done), rng), tr_

        rng, reset_rng = jax.random.split(rng)
        obs_d, state = jax.vmap(env.reset)(jax.random.split(reset_rng, B))
        (_, obs_d, carry, _, rng), traj = jax.lax.scan(env_step, (state, obs_d, init_carry, jnp.zeros(B), rng), None, T)
        last_obs, _ = ego_and_partner(obs_d)
        _, _, boot_task, boot_ent = model(carry, last_obs[None].astype(jnp.float32), c_idx[None])

        # ---- two value streams: game score and relative policy entropy ----
        adv_task, tgt_task = gae(traj['reward'], traj['values'], boot_task[0], ppo['gamma'], ppo['gae_lambda'], done=traj['done'])
        adv_ent, tgt_ent = gae(traj['h_rel'], traj['values_ent'], boot_ent[0], ppo['gamma'], ppo['gae_lambda'], done=traj['done'])
        p_idx_tb = jnp.broadcast_to(p_idx[None, :], (T, B))
        data = dict(obs=traj['obs'], legal=traj['legal'], action=traj['action'], log_prob=traj['log_prob'],
                    values=traj['values'], advantages=jax.lax.stop_gradient(adv_task + adv_ent * alphas[None, :]),
                    targets=tgt_task, targets_ent=tgt_ent, c_idx=crit_idx[p_idx_tb],
                    alphas=jnp.broadcast_to(alphas[None, :], (T, B)))

        # ---- PPO: whole trajectories per minibatch, from the zero recurrent state ----
        @nnx.scan(in_axes=(nnx.Carry, 0), out_axes=(nnx.Carry, 0))
        def minibatch_update(carry, mb):
            model, opt_state = carry

            def loss_fn(net):
                _, raw, v_task, v_ent = net(mb_carry, mb['obs'].astype(jnp.float32), mb['c_idx'])
                logits = masked_logits(raw, mb['legal'])
                log_prob = jnp.take_along_axis(jax.nn.log_softmax(logits), mb['action'][..., None], axis=-1).squeeze(-1)
                ratio = jnp.exp(log_prob - mb['log_prob'])
                adv = (mb['advantages'] - mb['advantages'].mean()) / (mb['advantages'].std() + 1e-8)
                eps = ppo['clip_eps']
                actor_loss = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - eps, 1 + eps) * adv).mean()
                v_clipped = mb['values'] + jnp.clip(v_task - mb['values'], -eps, eps)
                value_loss = 0.5 * jnp.maximum((v_task - mb['targets']) ** 2, (v_clipped - mb['targets']) ** 2).mean()
                value_loss_ent = 0.5 * jnp.square(v_ent - mb['targets_ent']).mean()
                # The entropy stream's reward is H(pi(.|s)), which does not depend on the sampled
                # action, so its advantage vanishes once the entropy critic is accurate. This direct
                # alpha * H term is what raises the entropy at the current state.
                h_rel, acting = relative_entropy(raw, mb['legal'])
                entropy_bonus = masked_mean(mb['alphas'] * h_rel, acting)
                return actor_loss - entropy_bonus + ppo['vf_coef'] * (value_loss + value_loss_ent)

            loss, grads = nnx.value_and_grad(loss_fn)(model)
            params = nnx.state(model, nnx.Param)
            updates, opt_state = opt.update(grads, opt_state, params)
            nnx.update(model, optax.apply_updates(params, updates))
            return (model, opt_state), loss

        @nnx.scan(in_axes=(nnx.Carry, 0), out_axes=(nnx.Carry, 0))
        def epoch(carry, epoch_rng):
            perm = jax.random.permutation(epoch_rng, B)                           # environments only
            shuffled = jax.tree.map(lambda x: jnp.take(x, perm, axis=1), data)
            mbs = jax.tree.map(lambda x: jnp.stack([x[:, i * mb_size:(i + 1) * mb_size]
                                                    for i in range(num_minibatches)]), shuffled)
            return minibatch_update(carry, mbs)

        rng, epoch_rng = jax.random.split(rng)
        (model, opt_state), losses = epoch((model, opt_state), jax.random.split(epoch_rng, ppo['update_epochs']))

        # ---- per-partner score (finished episodes only) -> entropy target -> alpha ----
        count = jnp.zeros(N).at[p_idx].add(traj['done'].sum(axis=0))
        partner_mean = jnp.zeros(N).at[p_idx].add(traj['finished_return'].sum(axis=0)) / jnp.maximum(count, 1.0)
        # a partner with no finished episode this iteration keeps its previous estimate
        sig_ema = jnp.where(count > 0, me['ema_decay'] * sig_ema + (1 - me['ema_decay']) * partner_mean, sig_ema)
        signal = jnp.where(j_goal > j_ref, jnp.clip((sig_ema - j_ref) / jnp.maximum(j_goal - j_ref, 1e-6), 0.0, 1.0), 0.0)
        ent_target = jnp.where(regulated, cap * (1.0 - signal), 0.0)

        _, raw, _, _ = model(init_carry, traj['obs'].astype(jnp.float32), data['c_idx'])
        h_now, acting = relative_entropy(raw, traj['legal'])
        h_now = jax.lax.stop_gradient(h_now)

        def alpha_loss_fn(la):                           # descending it raises alpha_i while entropy < target_i
            return masked_mean(la[p_idx_tb] * (h_now - ent_target[p_idx_tb]), acting * regulated[p_idx_tb])

        alpha_loss, alpha_grads = jax.value_and_grad(alpha_loss_fn)(log_alpha)
        alpha_updates, alpha_state = alpha_opt.update(alpha_grads, alpha_state, log_alpha)
        log_alpha = jnp.clip(optax.apply_updates(log_alpha, alpha_updates),
                             np.log(me['alpha_min']), np.log(me['alpha_max']))

        n_reg = jnp.maximum(regulated.sum(), 1)
        alpha = jnp.exp(log_alpha)
        level_count = level_onehot @ count
        level_return = (level_onehot @ (partner_mean * count)) / jnp.maximum(level_count, 1.0)
        metric = dict(
            ep_return=traj['finished_return'].sum() / jnp.maximum(traj['done'].sum(), 1.0),
            **{f'return_{lvl}': level_return[i] for i, lvl in enumerate(levels)},
            h_rel=masked_mean(traj['h_rel'], traj['acting']),
            target_mean=(ent_target * regulated).sum() / n_reg,
            signal_mean=(signal * regulated).sum() / n_reg,
            alpha_mean=(alpha * regulated).sum() / n_reg,
            alpha_min=jnp.where(regulated, alpha, jnp.inf).min(), alpha_max=jnp.where(regulated, alpha, -jnp.inf).max(),
            alpha_loss=alpha_loss, adv_ratio=adv_task.std() / (adv_ent.std() + 1e-8), loss=losses[-1, -1])
        return (model, opt_state, log_alpha, alpha_state, sig_ema, rng), metric

    window = min(tr['log_interval'], tr['num_iterations'])

    @nnx.jit
    def run_window(model, opt_state, log_alpha, alpha_state, sig_ema, rng):
        @nnx.scan(in_axes=(nnx.Carry, 0), out_axes=(nnx.Carry, 0))
        def body(carry, _):
            return iteration(*carry)
        return body((model, opt_state, log_alpha, alpha_state, sig_ema, rng), jnp.arange(window))

    opt_state = opt.init(nnx.state(model, nnx.Param))
    alpha_state = alpha_opt.init(log_alpha)
    log = Logger(cfg, out_dir, name=f'hanabi_maxent_seed{seed}')

    t0 = time.time()
    for w in range(start_iter // window, tr['num_iterations'] // window):
        (model, opt_state, log_alpha, alpha_state, sig_ema, _), metrics = run_window(
            model, opt_state, log_alpha, alpha_state, sig_ema, jax.random.PRNGKey(seed * 100003 + w))
        step = (w + 1) * window
        rec = {k: float(np.asarray(v).mean()) for k, v in metrics.items()}
        log.log(rec, step)
        print(f"[{step}/{tr['num_iterations']}] return {rec['ep_return']:6.3f}  "
              + ''.join(f"{lvl} {rec[f'return_{lvl}']:5.2f}  " for lvl in levels)
              + f"H_rel {rec['h_rel']:.3f} -> target {rec['target_mean']:.3f}  "
              f"alpha {rec['alpha_min']:.4f}..{rec['alpha_max']:.4f}  signal {rec['signal_mean']:.3f}  "
              f"{(time.time() - t0) / (step - start_iter):.2f} s/iter", flush=True)

        params = nnx.state(model, nnx.Param)
        if rec['ep_return'] > best_return:
            best_return = rec['ep_return']
            save(best_mgr, step, params)
        if step % tr['save_interval'] == 0 or step >= tr['num_iterations']:
            save(snap_mgr, step, params)
            np.savez(state_file, log_alpha=np.asarray(log_alpha), sig_ema=np.asarray(sig_ema), best_ret=np.asarray(best_return))
    log.close()
    print(f'done. best windowed return {best_return:.3f}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--resume', action='store_true', help='continue from the newest snapshot in out_dir')
    p.add_argument('--config', default=os.path.join(HERE, 'config', 'hanabi.yaml'))
    args = p.parse_args()
    prepare_out_dir(args.out_dir, args.resume)
    train(load_config(args.config), args.seed, args.out_dir, args.resume)


if __name__ == '__main__':
    main()
