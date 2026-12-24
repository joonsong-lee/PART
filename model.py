"""Networks (flax.nnx).

ActorCritic        the frozen partners: encoder -> [Dense + LayerNorm] -> [GRU / LSTM] -> actor and critic heads.
ActorCriticMaxEnt  the ego: a partner-blind actor trunk and a separate critic trunk that receives the
                   partner's one-hot index and outputs two values, V_task and V_entropy.

A 3-D observation (H, W, C) is encoded by a CNN (Overcooked), a 1-D observation by an MLP (Hanabi).
Every forward pass takes a sequence: obs is (T, B, ...) and the outputs are (T, B, ...).
"""
import flax.nnx as nnx
import jax
import jax.numpy as jnp


def _linear(din, dout, scale, rngs):
    return nnx.Linear(din, dout, kernel_init=nnx.initializers.orthogonal(scale),
                      bias_init=nnx.initializers.constant(0.0), rngs=rngs)


class CNNEncoder(nnx.Module):
    """Conv + ReLU per layer (SAME padding), flattened: (B, H, W, C) -> (B, out_dim)."""

    def __init__(self, obs_shape, cnn_layers, rngs, use_layernorm=False):
        H, W, C = obs_shape
        self.convs = []
        in_ch = C
        for out_ch, ks in cnn_layers:
            self.convs.append(nnx.Conv(in_ch, out_ch, kernel_size=(ks, ks), padding='SAME',
                                       kernel_init=nnx.initializers.orthogonal(jnp.sqrt(2)),
                                       bias_init=nnx.initializers.constant(0.0), rngs=rngs))
            in_ch = out_ch
        self.out_dim = H * W * in_ch
        self._use_layernorm = use_layernorm
        if use_layernorm:
            self.ln = nnx.LayerNorm(self.out_dim, rngs=rngs)

    def __call__(self, obs):
        x = obs
        for conv in self.convs:
            x = nnx.relu(conv(x))
        x = x.reshape(x.shape[0], -1)
        return self.ln(x) if self._use_layernorm else x


class MLPEncoder(nnx.Module):
    """Dense + ReLU stack for flat observations: (B, in_dim) -> (B, out_dim)."""

    def __init__(self, obs_shape, hidden, rngs, use_layernorm=False):
        (d,) = obs_shape
        self.layers = []
        for h in hidden:
            self.layers.append(_linear(d, h, jnp.sqrt(2), rngs))
            d = h
        self.out_dim = d
        self._use_layernorm = use_layernorm
        if use_layernorm:
            self.ln = nnx.LayerNorm(self.out_dim, rngs=rngs)

    def __call__(self, obs):
        x = obs
        for lin in self.layers:
            x = nnx.relu(lin(x))
        return self.ln(x) if self._use_layernorm else x


def _encoder(obs_shape, cnn_layers, mlp_layers, lstm_dim, rngs, use_layernorm):
    if len(obs_shape) == 1:
        return MLPEncoder(obs_shape, mlp_layers or [lstm_dim], rngs=rngs, use_layernorm=use_layernorm)
    return CNNEncoder(obs_shape, cnn_layers, rngs=rngs, use_layernorm=use_layernorm)


class ActorCritic(nnx.Module):
    """One trunk with an actor head and a critic head.

    use_pre_rnn_proj  Dense(lstm_dim) + ReLU + LayerNorm between the encoder and the recurrent cell
    use_deep_heads    Dense(lstm_dim) + ReLU + Dense(out) heads instead of a single Dense
    use_gru           GRU cell (carry: one array) instead of LSTM (carry: a pair of arrays)
    use_rnn           False removes the recurrent cell; the carry is then `()`
    """

    def __init__(self, obs_shape, cnn_layers, lstm_dim, action_dim, rngs, use_layernorm=False,
                 use_pre_rnn_proj=True, use_deep_heads=True, use_gru=False, use_rnn=True, mlp_layers=None):
        self.encoder = _encoder(obs_shape, cnn_layers, mlp_layers, lstm_dim, rngs, use_layernorm)
        self._use_pre_rnn_proj = use_pre_rnn_proj
        rnn_in = lstm_dim if use_pre_rnn_proj else self.encoder.out_dim
        if use_pre_rnn_proj:
            self.pre_rnn_proj = _linear(self.encoder.out_dim, lstm_dim, jnp.sqrt(2), rngs)
            self.pre_rnn_ln = nnx.LayerNorm(lstm_dim, rngs=rngs)

        self._use_rnn = use_rnn
        if use_rnn:
            cell = nnx.GRUCell if use_gru else nnx.OptimizedLSTMCell
            self.lstm = cell(in_features=rnn_in, hidden_features=lstm_dim, rngs=rngs)
        head_in = lstm_dim if use_rnn else rnn_in

        self._use_deep_heads = use_deep_heads
        if use_deep_heads:
            self.actor_hidden = _linear(head_in, lstm_dim, 2.0, rngs)
            self.actor_out = _linear(lstm_dim, action_dim, 0.01, rngs)
            self.critic_hidden = _linear(head_in, lstm_dim, 2.0, rngs)
            self.critic_out = _linear(lstm_dim, 1, 1.0, rngs)
        else:
            self.actor_head = _linear(head_in, action_dim, 0.01, rngs)
            self.critic_head = _linear(head_in, 1, 1.0, rngs)
        self.lstm_dim = lstm_dim

    def _encode(self, obs):
        x = self.encoder(obs)
        if self._use_pre_rnn_proj:
            x = self.pre_rnn_ln(nnx.relu(self.pre_rnn_proj(x)))
        return x

    def _actor(self, y):
        if self._use_deep_heads:
            return self.actor_out(nnx.relu(self.actor_hidden(y)))
        return self.actor_head(y)

    def _critic(self, y):
        if self._use_deep_heads:
            return self.critic_out(nnx.relu(self.critic_hidden(y))).squeeze(-1)
        return self.critic_head(y).squeeze(-1)

    def __call__(self, carry, obs):
        """carry, obs (T, B, ...) -> new_carry, logits (T, B, A), values (T, B)."""
        feats = nnx.vmap(self._encode, in_axes=0, out_axes=0)(obs)

        def step(carry, feat_t):
            if self._use_rnn:
                carry, y = self.lstm(carry, feat_t)
            else:
                y = feat_t
            return carry, (self._actor(y), self._critic(y))

        carry, (logits, values) = jax.lax.scan(step, carry, feats)
        return carry, logits, values

    @staticmethod
    def initialize_carry(batch_size, lstm_dim, use_gru=False):
        if use_gru:
            return jnp.zeros((batch_size, lstm_dim))
        return (jnp.zeros((batch_size, lstm_dim)), jnp.zeros((batch_size, lstm_dim)))


class ActorCriticMaxEnt(ActorCritic):
    """The ego. The actor is the inherited trunk and never sees the partner's identity. The critic
    is a second encoder + recurrent cell whose recurrent input is [features, one_hot(partner)],
    with two heads: V_task (`critic_*`) and V_entropy (`critic_ent_*`).

    The carry is the pair (actor_carry, critic_carry). The critic's one-hot width `num_partners`
    is part of the checkpoint: a checkpoint restores only into a model built with the same value.
    """

    def __init__(self, obs_shape, cnn_layers, lstm_dim, action_dim, rngs, num_partners, use_layernorm=False,
                 use_pre_rnn_proj=True, use_deep_heads=True, use_gru=False, mlp_layers=None):
        super().__init__(obs_shape, cnn_layers, lstm_dim, action_dim, rngs, use_layernorm=use_layernorm,
                         use_pre_rnn_proj=use_pre_rnn_proj, use_deep_heads=use_deep_heads, use_gru=use_gru,
                         use_rnn=True, mlp_layers=mlp_layers)
        self.num_partners = num_partners
        self.c_encoder = _encoder(obs_shape, cnn_layers, mlp_layers, lstm_dim, rngs, use_layernorm)
        c_rnn_in = lstm_dim if use_pre_rnn_proj else self.c_encoder.out_dim
        if use_pre_rnn_proj:
            self.c_pre_rnn_proj = _linear(self.c_encoder.out_dim, lstm_dim, jnp.sqrt(2), rngs)
            self.c_pre_rnn_ln = nnx.LayerNorm(lstm_dim, rngs=rngs)
        cell = nnx.GRUCell if use_gru else nnx.OptimizedLSTMCell
        self.c_lstm = cell(in_features=c_rnn_in + num_partners, hidden_features=lstm_dim, rngs=rngs)
        if use_deep_heads:
            self.critic_ent_hidden = _linear(lstm_dim, lstm_dim, 2.0, rngs)
            self.critic_ent_out = _linear(lstm_dim, 1, 1.0, rngs)
        else:
            self.critic_ent_head = _linear(lstm_dim, 1, 1.0, rngs)

    def _c_encode(self, obs):
        x = self.c_encoder(obs)
        if self._use_pre_rnn_proj:
            x = self.c_pre_rnn_ln(nnx.relu(self.c_pre_rnn_proj(x)))
        return x

    def _critic_ent(self, y):
        if self._use_deep_heads:
            return self.critic_ent_out(nnx.relu(self.critic_ent_hidden(y))).squeeze(-1)
        return self.critic_ent_head(y).squeeze(-1)

    def __call__(self, carry, obs, partner_idx):
        """carry, obs (T, B, ...), partner_idx (T, B) int -> new_carry, logits (T, B, A), v_task, v_entropy."""
        a_feats = nnx.vmap(self._encode, in_axes=0, out_axes=0)(obs)
        c_feats = nnx.vmap(self._c_encode, in_axes=0, out_axes=0)(obs)
        onehot = jax.nn.one_hot(partner_idx, self.num_partners)

        def step(carry, inp):
            a_c, c_c = carry
            a_f, c_f, oh = inp
            a_c, y_a = self.lstm(a_c, a_f)
            c_c, y_c = self.c_lstm(c_c, jnp.concatenate([c_f, oh], axis=-1))
            return (a_c, c_c), (self._actor(y_a), self._critic(y_c), self._critic_ent(y_c))

        carry, (logits, v_task, v_ent) = jax.lax.scan(step, carry, (a_feats, c_feats, onehot))
        return carry, logits, v_task, v_ent

    @staticmethod
    def initialize_carry(batch_size, lstm_dim, use_gru=False):
        return (ActorCritic.initialize_carry(batch_size, lstm_dim, use_gru=use_gru),
                ActorCritic.initialize_carry(batch_size, lstm_dim, use_gru=use_gru))


def split_params(module):
    """-> (graphdef, params, rest); rebuild with nnx.merge(graphdef, params, rest)."""
    return nnx.split(module, nnx.Param, nnx.Not(nnx.Param))
