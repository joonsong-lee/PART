"""Adaptive per-partner maximum-entropy ego on Overcooked (JaxMARL).

    python train_overcooked.py --layout coord_ring --seed 42 --out_dir runs/coord_ring_seed42

Each iteration plays one fixed-length episode in every environment, each against one frozen partner
drawn uniformly from the pool, then does one PPO update. Every partner i has its own temperature
alpha_i and its own entropy target, which falls from the cap to 0 as the ego's return with that
partner rises from J_ref_i to J_goal_i.

Writes <out_dir>/best_model/ac (the final ego, orbax), snapshots/ac (periodic, used by --resume),
maxent_state.npz, metrics.jsonl and run.json.
"""
import argparse
import json
import os

import distrax
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.core.frozen_dict import FrozenDict
from jaxmarl.environments.overcooked import Overcooked
from jaxmarl.environments.overcooked.layouts import overcooked_layouts
from tqdm import tqdm

from model import ActorCritic, ActorCriticMaxEnt, split_params
from train_common import (HERE, Logger, gae, load_config, load_goals, load_partners, make_manager, prepare_out_dir,
                          restore_latest, save)

jax.config.update("jax_default_matmul_precision", "tensorfloat32")



def train(cfg, seed, out_dir, resume):
    layout, T = cfg['env']['layout'], cfg['env']['max_episode_length']
    me, ppo, m, m_pool, tr = cfg['maxent'], cfg['ppo'], cfg['model'], cfg['pool']['model'], cfg['train']
    B, num_minibatch = tr['batch_size'], ppo['num_minibatch']
    gamma, lam, clip = ppo['gamma'], ppo['lambda_'], ppo['clip']

    env = Overcooked(layout=FrozenDict(overcooked_layouts[layout]), random_reset=False, max_steps=T)
    obs0, _ = env.reset(jax.random.PRNGKey(0))
    obs_shape, action_dim = obs0['agent_0'].shape, env.action_space('agent_0').n
    print(f'Env: {layout}, obs {obs_shape}, actions {action_dim}')

    partner_ref = ActorCritic(obs_shape, m_pool['cnn_layers'], m_pool['lstm_dim'], action_dim, nnx.Rngs(0),
                              use_layernorm=m_pool['use_layernorm'], use_pre_rnn_proj=m_pool['use_pre_rnn_proj'],
                              use_deep_heads=m_pool['use_deep_heads'], use_gru=m_pool['use_gru'],
                              use_rnn=m_pool['use_rnn'])
    partner_gd, partner_rest, partner_params, keys = load_partners(cfg['pool'], partner_ref)
    N = len(keys)                                       # number of partners = width of the critic's one-hot
    j_ref, j_goal = (jnp.asarray(x) for x in load_goals(cfg['pool']['goals'], keys))
    assert bool((j_goal > j_ref).all()), 'every partner needs J_goal > J_ref'
    cap = me['target_cap'] * float(np.log(action_dim))
    with open(os.path.join(out_dir, 'run.json'), 'w') as f:
        json.dump(dict(config=cfg, seed=seed, num_partners=N, partner_keys=keys), f, indent=2)

    rng, init_rng = jax.random.split(jax.random.PRNGKey(seed))
    model = ActorCriticMaxEnt(obs_shape, m['cnn_layers'], m['lstm_dim'], action_dim, nnx.Rngs(int(init_rng[0])),
                              num_partners=N, use_layernorm=m['use_layernorm'],
                              use_pre_rnn_proj=m['use_pre_rnn_proj'], use_deep_heads=m['use_deep_heads'],
                              use_gru=m['use_gru'])
    opt = optax.chain(optax.clip_by_global_norm(ppo['max_grad_norm']),
                      optax.adamw(ppo['learning_rate'], b1=ppo['b1'], b2=ppo['b2'], eps=ppo['eps'],
                                  weight_decay=ppo['weight_decay']))
    alpha_opt = optax.adam(me['alpha_lr'])
    shaping_schedule = optax.linear_schedule(1.0, 0.0, tr['reward_shaping_iters'])

    log_alpha = jnp.full((N,), np.log(me['alpha_init']), jnp.float32)
    sig_ema = j_ref                                     # return estimate per partner, started at the floor

    window = min(tr['window'], tr['num_iterations'])
    snap_dir, final_dir = os.path.join(out_dir, 'snapshots', 'ac'), os.path.join(out_dir, 'best_model', 'ac')
    state_file = os.path.join(out_dir, 'maxent_state.npz')
    start_window = 0
    if resume:
        latest, restored = restore_latest(snap_dir, split_params(model)[1])
        if latest is not None:
            nnx.update(model, restored)
            z = np.load(state_file)
            log_alpha, sig_ema = jnp.asarray(z['log_alpha']), jnp.asarray(z['sig_ema'])
            start_window = latest // window
            for _ in range(start_window):               # replay the per-window key splits of the finished part
                rng, _ = jax.random.split(rng)
            print(f'Resumed from iteration {latest}')
    opt_state = opt.init(nnx.state(model, nnx.Param))
    alpha_state = alpha_opt.init(log_alpha)

    ego_carry = ActorCriticMaxEnt.initialize_carry(B, m['lstm_dim'], use_gru=m['use_gru'])
    mb_size = B // num_minibatch
    mb_carry = ActorCriticMaxEnt.initialize_carry(mb_size, m['lstm_dim'], use_gru=m['use_gru'])
    partner_carry = (ActorCritic.initialize_carry(B, m_pool['lstm_dim'], use_gru=m_pool['use_gru'])
                     if m_pool['use_rnn'] else ())

    # the ego sits in seat agent_0 in the first half of the environments and in agent_1 in the rest
    ego_is_0 = jnp.arange(B) < B // 2
    obs_mask = ego_is_0[:, None, None, None]

    @nnx.vmap(in_axes=(nnx.StateAxes({nnx.Param: 0, nnx.RngState: None}), 0, 0), out_axes=(0, 0))
    def partner_forward(partner, carry, obs):
        """One partner per environment: stacked params on axis 0."""
        carry, logits, _ = partner(jax.tree.map(lambda x: x[None], carry), obs[None, None].astype(jnp.float32))
        return jax.tree.map(lambda x: x[0], carry), logits[0, 0]

    def iteration(model, opt_state, log_alpha, alpha_state, sig_ema, rng, cur_iter):
        # ---- rollout: one partner per environment, uniform, fixed for the episode ----
        rng, pick_rng = jax.random.split(rng)
        p_idx = jax.random.randint(pick_rng, (B,), 0, N)
        partner = nnx.merge(partner_gd, jax.tree.map(lambda x: x[p_idx], partner_params), partner_rest)
        alphas = jax.lax.stop_gradient(jnp.exp(log_alpha)[p_idx])                 # (B,)

        def env_step(runner, _):
            env_state, e_obs, p_obs, e_carry, p_carry, rng = runner
            e_carry, logits, v_task, v_ent = model(e_carry, e_obs[None].astype(jnp.float32), p_idx[None])
            pi = distrax.Categorical(logits=logits[0])
            rng, a_rng = jax.random.split(rng)
            act = pi.sample(seed=a_rng)
            p_carry, p_logits = partner_forward(partner, p_carry, p_obs)
            rng, pa_rng = jax.random.split(rng)
            p_act = distrax.Categorical(logits=p_logits).sample(seed=pa_rng)
            rng, s_rng = jax.random.split(rng)
            obs, env_state, rew, _, info = jax.vmap(env.step)(
                jax.random.split(s_rng, B), env_state,
                {'agent_0': jnp.where(ego_is_0, act, p_act), 'agent_1': jnp.where(ego_is_0, p_act, act)})
            shaped = info['shaped_reward']
            tr_ = dict(obs=e_obs, action=act, log_prob=pi.log_prob(act), entropy=pi.entropy(),
                       values=v_task[0], values_ent=v_ent[0],
                       reward=jnp.where(ego_is_0, rew['agent_0'], rew['agent_1']),
                       shaped=jnp.where(ego_is_0, shaped['agent_0'], shaped['agent_1']))
            runner = (env_state, jnp.where(obs_mask, obs['agent_0'], obs['agent_1']),
                      jnp.where(obs_mask, obs['agent_1'], obs['agent_0']), e_carry, p_carry, rng)
            return runner, tr_

        rng, reset_rng = jax.random.split(rng)
        obs, env_state = jax.vmap(env.reset)(jax.random.split(reset_rng, B))
        runner = (env_state, jnp.where(obs_mask, obs['agent_0'], obs['agent_1']),
                  jnp.where(obs_mask, obs['agent_1'], obs['agent_0']), ego_carry, partner_carry, rng)
        runner, traj = jax.lax.scan(env_step, runner, None, T)
        _, last_obs, _, last_carry, _, rng = runner
        _, _, boot_task, boot_ent = model(last_carry, last_obs[None].astype(jnp.float32), p_idx[None])

        # ---- two value streams: task reward (+ annealed shaped reward) and policy entropy ----
        shaping = shaping_schedule(cur_iter)
        adv_task, tgt_task = gae(traj['reward'] + traj['shaped'] * shaping, traj['values'], boot_task[0], gamma, lam, unroll=16)
        adv_ent, tgt_ent = gae(traj['entropy'], traj['values_ent'], boot_ent[0], gamma, lam, unroll=16)
        data = dict(obs=traj['obs'], action=traj['action'], log_prob=traj['log_prob'],
                    advantages=jax.lax.stop_gradient(adv_task + adv_ent * alphas[None, :]),
                    targets=tgt_task, targets_ent=tgt_ent,
                    alphas=jnp.broadcast_to(alphas[None, :], (T, B)),
                    p_idx=jnp.broadcast_to(p_idx[None, :], (T, B)))

        # ---- PPO: whole trajectories per minibatch, from the zero recurrent state ----
        @nnx.scan(in_axes=(nnx.Carry, 0), out_axes=(nnx.Carry, 0))
        def minibatch_update(carry, mb):
            model, opt_state = carry

            def loss_fn(net):
                _, logits, v_task, v_ent = net(mb_carry, mb['obs'].astype(jnp.float32), mb['p_idx'])
                pi = distrax.Categorical(logits=logits)
                ratio = jnp.exp(pi.log_prob(mb['action']) - mb['log_prob'])
                adv = (mb['advantages'] - mb['advantages'].mean()) / (mb['advantages'].std() + 1e-8)
                actor_loss = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - clip, 1 + clip) * adv).mean()
                value_loss = 0.5 * jnp.square(v_task - mb['targets']).mean()
                value_loss_ent = 0.5 * jnp.square(v_ent - mb['targets_ent']).mean()
                # The entropy stream's reward is H(pi(.|s)), which does not depend on the sampled
                # action, so its advantage vanishes once the entropy critic is accurate. This direct
                # alpha * H term is what raises the entropy at the current state.
                entropy_bonus = (mb['alphas'] * pi.entropy()).mean()
                return actor_loss - entropy_bonus + ppo['value_coef'] * (value_loss + value_loss_ent)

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
                                                    for i in range(num_minibatch)]), shuffled)
            return minibatch_update(carry, mbs)

        rng, epoch_rng = jax.random.split(rng)
        (model, opt_state), losses = epoch((model, opt_state), jax.random.split(epoch_rng, ppo['num_epochs']))

        # ---- per-partner return -> entropy target -> alpha ----
        ep_return = traj['reward'].sum(axis=0)                                    # task reward only
        count = jnp.zeros(N).at[p_idx].add(1.0)
        partner_mean = jnp.zeros(N).at[p_idx].add(ep_return) / jnp.maximum(count, 1.0)
        # a partner that was not drawn this iteration keeps its previous estimate
        sig_ema = jnp.where(count > 0, me['ema_decay'] * sig_ema + (1 - me['ema_decay']) * partner_mean, sig_ema)
        signal = jnp.clip((sig_ema - j_ref) / jnp.maximum(j_goal - j_ref, 1e-6), 0.0, 1.0)
        ent_target = cap * (1.0 - signal)

        _, logits, _, _ = model(ego_carry, traj['obs'].astype(jnp.float32), data['p_idx'])
        entropy_now = jax.lax.stop_gradient(distrax.Categorical(logits=logits).entropy())

        def alpha_loss_fn(la):                           # descending it raises alpha_i while entropy < target_i
            return (la[data['p_idx']] * (entropy_now - ent_target[data['p_idx']])).mean()

        alpha_loss, alpha_grads = jax.value_and_grad(alpha_loss_fn)(log_alpha)
        alpha_updates, alpha_state = alpha_opt.update(alpha_grads, alpha_state, log_alpha)
        log_alpha = jnp.clip(optax.apply_updates(log_alpha, alpha_updates),
                             np.log(me['alpha_min']), np.log(me['alpha_max']))

        metric = dict(shaped_return=traj['shaped'].sum(axis=0).mean(), loss=losses[-1, -1], alpha_loss=alpha_loss,
                      entropy=traj['entropy'].mean(), adv_ratio=adv_task.std() / (adv_ent.std() + 1e-8))
        return (model, opt_state, log_alpha, alpha_state, sig_ema), (metric, p_idx, ep_return, ent_target, signal)

    @nnx.jit
    def run_window(model, opt_state, log_alpha, alpha_state, sig_ema, rngs, iters):
        @nnx.scan(in_axes=(nnx.Carry, 0), out_axes=(nnx.Carry, 0))
        def body(carry, x):
            return iteration(*carry, *x)
        return body((model, opt_state, log_alpha, alpha_state, sig_ema), (rngs, iters))

    log = Logger(cfg, out_dir, name=f'maxent_{layout}_seed{seed}')
    snap_mgr = make_manager(snap_dir, tr['keep_snapshots'])
    for w in tqdm(range(start_window, max(1, tr['num_iterations'] // window))):
        rng, scan_rng = jax.random.split(rng)
        (model, opt_state, log_alpha, alpha_state, sig_ema), (metrics, p_idx, returns, target, signal) = run_window(
            model, opt_state, log_alpha, alpha_state, sig_ema,
            jax.random.split(scan_rng, window), jnp.arange(w * window, (w + 1) * window))
        step = (w + 1) * window

        # mean return per partner over the window, then mean / min / max across partners
        total, count = np.zeros(N), np.zeros(N)
        np.add.at(total, np.asarray(p_idx).reshape(-1), np.asarray(returns).reshape(-1))
        np.add.at(count, np.asarray(p_idx).reshape(-1), 1)
        per_partner = total[count > 0] / count[count > 0]
        alpha, target, signal = np.exp(np.asarray(log_alpha)), np.asarray(target)[-1], np.asarray(signal)[-1]
        rec = dict(mean_return=float(per_partner.mean()), min_return=float(per_partner.min()),
                   max_return=float(per_partner.max()),
                   **{k: float(np.asarray(v).mean()) for k, v in metrics.items()},
                   alpha_mean=float(alpha.mean()), alpha_min=float(alpha.min()), alpha_max=float(alpha.max()),
                   target_mean=float(target.mean()), target_max=float(target.max()),
                   signal_mean=float(signal.mean()), signal_min=float(signal.min()))
        log.log(rec, step)
        print(f"iter {step}  return {rec['mean_return']:7.2f} (min {rec['min_return']:6.2f} max {rec['max_return']:6.2f})  "
              f"alpha {alpha.min():.5f}..{alpha.max():.5f}  target {target.min():.3f}..{target.max():.3f}  "
              f"signal {signal.mean():.3f}", flush=True)
        if step % tr['save_interval'] == 0:
            save(snap_mgr, step, nnx.state(model, nnx.Param))
            np.savez(state_file, log_alpha=np.asarray(log_alpha), sig_ema=np.asarray(sig_ema))

    save(make_manager(final_dir, 1), tr['num_iterations'], nnx.state(model, nnx.Param))
    np.savez(state_file, log_alpha=np.asarray(log_alpha), sig_ema=np.asarray(sig_ema))
    log.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--layout', required=True,
                   help='cramped_room | coord_ring | forced_coord | asymm_advantages | counter_circuit')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--resume', action='store_true', help='continue from the newest snapshot in out_dir')
    p.add_argument('--config', default=None, help='default: config/overcooked/<layout>.yaml')
    args = p.parse_args()
    cfg = load_config(args.config or os.path.join(HERE, 'config', 'overcooked', f'{args.layout}.yaml'))
    assert cfg['env']['layout'] == args.layout, (cfg['env']['layout'], args.layout)
    prepare_out_dir(args.out_dir, args.resume)
    train(cfg, args.seed, args.out_dir, args.resume)


if __name__ == '__main__':
    main()
