# PART: Per-Partner Adaptive Entropy-Regularized Training for Zero-Shot Coordination

The trainers do **not** build the partner population. Before training you prepare two things:

1. a **population** of frozen partner policies, and
2. a **goals file** with two return values per partner, in `goals/`.

## Install


## 1. Population

A directory with one sub-directory per agent and, inside it, one checkpoint per skill level:

```
populations/coord_ring/
  agent_0/
    best_model/ac/<step>/...     the trained agent
    mid_level/ac/<step>/...      the same agent partway through its training
    initial/ac/<step>/...        the same agent before training (step 0)
  agent_1/
    ...
```

- Each `<agent>/<level>` checkpoint is one partner. 
- The level names are free; list them under `pool.levels`. A level that is missing for an agent is skipped.
- Agents are read in numeric order (`agent_0, agent_1, ...`) and levels in the order of `pool.levels`.
- Each `ac` directory is an [orbax] `CheckpointManager` directory holding
  the parameters of `model.ActorCritic`, saved as
  `StandardSave(nnx.state(model, nnx.Param))`. The newest step is loaded.
- The architecture of the checkpoints must match `pool.model` in the config or you should edit the architecture.
- Hanabi only: a checkpoint of a level other than `initial` that is still at step 0 is treated as an
  agent that never trained and is skipped.

Any method can produce the population (self-play, maximum-entropy population training, ...), as long
as the checkpoints have this layout.

Set the location in the config: `pool.dir` (default `populations/<layout>` and `populations/hanabi`).

## 2. Goals file

One JSON file per environment in `goals/`: `goals/<layout>.json` for each Overcooked layout and
`goals/hanabi.json`. The config points to it with `pool.goals`. Each file has one entry per partner.

Both values are episode returns of the ego paired with that partner (Overcooked: sparse delivery
reward of one episode; Hanabi: final score):

Every loaded partner needs an entry, and `J_goal` must be larger than `J_ref`.

The files in `goals/` hold the values for the populations used in the paper. Goal values belong to
one specific population: partner `agent_3/mid_level` of another population is a different policy, so
**replace these files with values measured on your own population.**


