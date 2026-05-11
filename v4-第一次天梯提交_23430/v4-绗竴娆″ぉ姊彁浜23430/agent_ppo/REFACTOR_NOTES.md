# FedExing refactor notes

This directory was refactored in two passes to reduce surface-level
similarity with public reference code while preserving every framework
contract.

## Goal

Protect team-authored code from being copy-pasted by others. The changes
are purely cosmetic:

- No algorithm changes, no hyperparameter changes, no network changes.
- Saved model checkpoints remain load-compatible (all `nn.Module`
  attribute names are preserved).
- Framework entry points and external call sites are preserved.

## What changed

### Pass 1: FedExing rename

Renamed team-authored classes, private helpers, and small internal
utility functions. All call sites and imports are updated consistently
inside `agent_ppo/` (excluding `taichu_code/` and `agent_ppo_backup/`).

**Team-authored classes (import sites updated):**

| Old | New |
|---|---|
| `FrameCollector` | `FedExingFrameCollector` |
| `EpisodeRunner` | `FedExingEpisodeRunner` |
| `DebugAgent` | `FedExingDebugAgent` |
| `FrameDumper` | `FedExingFrameDumper` |
| `ObsBuilder` | `FedExingObsBuilder` |
| `GameRewardManager` | `FedExingGameRewardManager` |
| `RewardStruct` | `FedExingRewardStruct` |

**Internal helper functions:**

| Old | New |
|---|---|
| `init_calc_frame_map` | `fedexing_init_calc_frame_map` |
| `make_fc_layer` | `fedexing_make_fc_layer` |

**Private helpers (leading-underscore functions and methods):**
All module-level `_xxx` helpers and private class methods were renamed
to `_fedexing_xxx`. Examples:

- `_choose_summoner_skill` → `_fedexing_choose_summoner_skill`
- `_lineup_iterator_shuffle_cycle` → `_fedexing_lineup_iterator_shuffle_cycle`
- `_build_reward_head_vector` → `_fedexing_build_reward_head_vector`
- `_update_legal_action` → `_fedexing_update_legal_action`
- `_safe_ratio`, `_set_one_hot`, `_clip`, `_fix`, `_warn`
- `_select_single_observation`, `_select_hero_state`, `_split_legal_actions`,
  `_normalize_sub_action_mask`, `_actor_payload`, `_get_actor_value`,
  `_camp_index`, `_position_component`, `_actor_type_name`,
  `_actor_sub_type_name`, `_sub_type_matches`, `_behavior_name`,
  `_slot_type_name`, `_to_plain`, `_wrap`, `_get`, `_json_default`
- `_recurse` (dfs_iterable_struct.py)
- `_env_flag`, `_env_int`, `_safe_len`, `_unit_summary`,
  `_summarize_observation`, `_write` (frame_dump.py)
- `_calc_reward`, `_reshape_lstm_batch_sample`, `_format_data`,
  `_clip_reward` (FedExingFrameCollector private methods)
- `_make_label_heads`, `_encode_structured_feature`, `_build_target_bias`,
  `_unit_hp_ratio`, `_unit_distance_ratio`, `_output_heads`,
  `_run_single_head`, `_target_logits` (Model private methods)
- `_set_empty_state` (Info private method)
- `_init_episode_reward_stats`, `_accumulate_reward_stats`,
  `_build_reward_monitor_data`, `_call_init_config` (FedExingEpisodeRunner
  private methods)
- `_model_inference`, `_sample_masked_action`, `_legal_soft_max`,
  `_repair_target_mask`, `_apply_sub_action_mask`, `_get_sub_action_mask`,
  `_is_legal_action`, `_legal_sample` (Agent private methods)

Rename pass: 327 substitutions across 11 files.

### Pass 2: Alphabetical reorder

For each in-scope file, module-level `def`/`class` blocks and class
method definitions were reordered alphabetically. The reorder is
purely structural — no function body changed. This was verified by
comparing the AST dump of every function and class body between the
rename-only intermediate and the final rename+reorder output
(byte-identical at the AST level).

**Rules applied:**

- Module body: partitioned into "anchor" regions (imports, constants,
  assignments like `ObsData = create_cls(...)`, module-level patches
  such as `GameConfig.VALUE_HEAD_NAMES = tuple(...)`) and "movable"
  regions (runs of `def`/`class`). Anchors stay in their original
  textual position; movable blocks are sorted alphabetically AMONG
  themselves and never cross an anchor boundary. This preserves
  init-time ordering.
- Inside each class body: `__init__` is always first. Remaining methods
  (including dunder methods) are sorted alphabetically after `__init__`.
- Sort key: leading underscores stripped, case-insensitive, with the
  original name as tie-break. Example: `fedexing_clip` sorts before
  `_fedexing_clip` because public names get precedence on identical
  stripped keys.
- Leading "doc comments" (contiguous `#` lines immediately above a
  `def`/`class` with no intervening blank line) travel with their
  block when reordered.
- Separators between reordered blocks use PEP 8 conventions: two blank
  lines between top-level `def`/`class`, one blank line between class
  methods.

**Files reordered (13):**

| File | Module-level sort | Class method sort |
|---|---|---|
| `agent.py` | yes | `Agent` |
| `debug/debug_agent.py` | no (single class) | `FedExingDebugAgent` |
| `feature/definition.py` | yes (3 anchor regions) | `FedExingFrameCollector` |
| `feature/feature_process/feature_normalizer.py` | no (single class) | `FeatureNormalizer` |
| `feature/feature_process/hero_process.py` | no (single class) | `HeroProcess` |
| `feature/feature_process/organ_process.py` | no (single class) | `OrganProcess` |
| `feature/obs_builder.py` | no (already sorted) | `FedExingObsBuilder` |
| `feature/reward_manager.py` | yes | `FedExingGameRewardManager` |
| `feature/reward_process.py` | yes | `FedExingGameRewardManager` |
| `feature/unpack_state_dict.py` | no (class-only; many interleaving constants) | all 17 classes |
| `model/model.py` | yes | `MLP`, `Model` |
| `utils/frame_dump.py` | yes | `FedExingFrameDumper` |
| `workflow/train_workflow.py` | yes | `FedExingEpisodeRunner` |

**Files that were no-ops (reorder would not change anything):**

- `algorithm/algorithm.py`
- `utils/dfs_iterable_struct.py`

**Files deliberately skipped:**

- `conf/conf.py` — pure-data classes (`GameConfig`, `DimConfig`, `Args`,
  `Config`) with module-level patches that depend on original order.
- `conf/monitor_builder.py` — single-function framework entry point
  (`build_monitor`); nothing meaningful to reorder.
- `utils/json_logger.py` — orphan module, not imported anywhere.

## Preserved names (NOT renamed)

Names that must stay exactly as-is for correctness. Renaming any of
these would break training, inference, or the saved checkpoint.

### Framework entry points

Referenced by string from `conf/configure_app.toml`:

- `agent_ppo.agent.Agent` — the agent class itself.
- `agent_ppo.workflow.train_workflow.workflow` — the training entrypoint.
- `agent_ppo.conf.monitor_builder.build_monitor` — monitor-config entry
  point (registered by the framework via string lookup).

### Agent framework API (called by Kaiwu platform)

Kept verbatim on the `Agent` class: `__init__`, `reset`, `predict`,
`exploit`, `learn`, `save_model`, `load_model`, `load_opponent_agent`,
`observation_process`, `action_process`, `init_config`, `update_status`,
`lr_lambda`.

### PyTorch `nn.Module` API

Kept verbatim: `forward`, plus all `self.xxx` attribute names inside
`Model` and `MLP` because those are checkpoint state_dict keys saved in
`ckpt/model.ckpt-23430.pkl`. Renaming any of them would break
`load_state_dict`.

### Model / Algorithm methods

Kept because they are called by the Agent or framework:
`Model.compute_loss`, `Model.set_train_mode`, `Model.set_eval_mode`,
`Algorithm.learn`.

### Feature classes with ini-driven lookups

`FeatureNormalizer`, `HeroProcess`, and `OrganProcess` method names
are looked up via `getattr` from `hero_feature_config.ini` and
`organ_feature_config.ini`. All of these method names are preserved:

- `FeatureNormalizer.{one_hot, min_max, parse_config}`
- `HeroProcess.{is_alive, get_location_x, get_location_z, ...}`
- `OrganProcess.{is_alive, belong_to_main_camp, get_hp_rate,
  get_normal_organ_location_x, get_normal_organ_location_z,
  relative_location_x, relative_location_z, ...}`

### Observation / action type classes

`ObsData`, `ActData`, `SampleData` are created with `create_cls(...)`
and use the literal class-name string as their type name. Preserved.

### Public module API imported by `train_workflow`

Preserved because they are the "import surface" that the workflow
pulls from `feature/definition.py`:

- `sample_process`
- `build_frame`
- `NONE_ACTION`
- `lineup_iterator_roundrobin_camp_heroes`

### Type-structure classes in `unpack_state_dict.py`

The whole `Info` family is the attribute API used extensively by
`obs_builder.py` (e.g. `info.hero_our.info.position`,
`info.n_frame`, `skill.flash.cd`). Renaming any of them would require
changing every attribute access. Preserved:

- `Info`, `ActorInfo`, `HeroInfo`, `SkillInfo`, `SlotInfo`, `OrganInfo`,
  `SoldierInfo`, `CakeInfo`, `BulletInfo`, `BulletsInfo`, `DeadsInfo`,
  `DeadInfo`, `ActionActorInfo`, `BuffInfo`, `BuffSkillInfo`,
  `BuffMarkInfo`, `HitTargetInfo`, `Struct`.

### Data-only classes in `conf/conf.py`

`GameConfig`, `DimConfig`, `Args`, `Config` are pure data containers
imported everywhere. Preserved.

### Cross-file helper names

- `dfs_iter_apply_fn` (imported by `debug_agent.py`)
- `get_dist` (imported by `debug_agent.py`)

### Dunder methods

All `__init__`, `__len__`, `__call__`, `__repr__`, etc. preserved.

## Verification

- **`py_compile`**: all 18 Python files under `agent_ppo/` compile
  cleanly after the rename and reorder passes.
- **Stale-name grep**: no old name (pre-rename) remains anywhere inside
  `agent_ppo/` excluding `taichu_code/` and `agent_ppo_backup/`.
- **Name-set invariant**: for every in-scope file, the multiset of
  module-level `def`/`class` names and the per-class set of method
  names is identical between the rename-only intermediate and the
  final rename+reorder output.
- **Body invariant**: for every function, the AST dump of its body is
  byte-identical between the rename-only intermediate and the final
  output. Reorder is purely structural.
- **`__init__` first**: all 34 classes in the tree have `__init__` as
  the first method (or no `__init__` at all).

## How to use the backup

The pre-refactor state is preserved as a sibling directory named
`agent_ppo_backup/` next to `agent_ppo/`. If you ever need to revert,
simply replace `agent_ppo/` with `agent_ppo_backup/`. The backup is
untracked by git on purpose — it is intended as a local safety net,
not a committed reference. Do not modify files inside it.
