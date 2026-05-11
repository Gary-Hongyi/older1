#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any, Iterable, Optional

import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

from kaiwudrl.interface.agent import BaseAgent

from agent_diy.algorithm.algorithm import FedExingAlgorithm
from agent_diy.conf.conf import Config
from agent_diy.feature.definition import ActData, ObsData
from agent_diy.model.model import FedExingModel


SUMMONER_SKILL_MAP = {
    80102: "heal",
    80109: "sprint",
    80104: "smite",
    80108: "execute",
    80110: "frenzy",
    80105: "interference",
    80103: "stun",
    80107: "cleanse",
    80121: "weaken",
    80115: "flash",
}


@dataclass
class FedExingUnitState:
    runtime_id: int = 0
    config_id: int = 0
    camp: int = -1
    hp: int = 0
    max_hp: int = 1
    position: Optional[np.ndarray] = None
    attack_range: int = 0
    sub_type: Any = None

    def FedExing_alive(self) -> bool:
        return self.hp > 0

    alive = property(FedExing_alive)

    def FedExing_hp_ratio(self) -> float:
        return float(self.hp) / max(float(self.max_hp), 1.0)

    hp_ratio = property(FedExing_hp_ratio)


@dataclass
class FedExingParsedState:
    frame_no: int
    camp: int
    player_id: int
    my_hero: FedExingUnitState
    enemy_hero: FedExingUnitState
    own_tower: FedExingUnitState
    enemy_tower: FedExingUnitState
    own_spring: FedExingUnitState
    enemy_soldiers: list[FedExingUnitState]
    own_soldiers: list[FedExingUnitState]
    river_crab: FedExingUnitState


class FedExingActionRepair:
    def __init__(self):
        self.label_sizes = Config.LABEL_SIZE_LIST
        self.expected_legal_len = sum(self.label_sizes[:-1]) + self.label_sizes[0] * self.label_sizes[-1]

    def FedExing_split_legal(self, legal_action: Iterable[Any]):
        if legal_action is None:
            legal_action = []
        legal = np.asarray(legal_action, dtype=np.float32)
        if legal.size != self.expected_legal_len:
            return None

        parts = []
        offset = 0
        for size in self.label_sizes[:-1]:
            parts.append(legal[offset : offset + size])
            offset += size
        parts.append(legal[offset:].reshape(self.label_sizes[0], self.label_sizes[-1]))
        return parts

    def FedExing_sub_mask(self, observation: dict, button: int) -> np.ndarray:
        raw_mask = observation.get("sub_action_mask", {})
        mask = None
        if isinstance(raw_mask, dict):
            mask = raw_mask.get(str(button), raw_mask.get(button))
        elif isinstance(raw_mask, list) and 0 <= button < len(raw_mask):
            mask = raw_mask[button]

        if mask is None:
            return np.ones(len(self.label_sizes), dtype=np.int32)
        mask = np.asarray(mask, dtype=np.int32).reshape(-1)
        if mask.size != len(self.label_sizes):
            return np.ones(len(self.label_sizes), dtype=np.int32)
        return mask

    def FedExing_button_legal(self, observation: dict, button: int) -> bool:
        parts = self.FedExing_split_legal(observation.get("legal_action", []))
        if parts is None:
            return True
        return 0 <= button < self.label_sizes[0] and bool(parts[0][button] > 0)

    def FedExing_repair(self, observation: dict, action: Iterable[int]) -> list[int]:
        parts = self.FedExing_split_legal(observation.get("legal_action", []))
        if action is None:
            action = Config.DEFAULT_ACTION
        repaired = np.asarray(list(action), dtype=np.int32).reshape(-1)
        if repaired.size != len(self.label_sizes):
            repaired = np.asarray(Config.DEFAULT_ACTION, dtype=np.int32)

        repaired = np.clip(repaired, 0, [size - 1 for size in self.label_sizes]).astype(np.int32)
        if parts is None:
            return self.FedExing_apply_sub_mask(observation, repaired).tolist()

        if not self.FedExing_is_choice_legal(parts[0], repaired[0]):
            repaired[0] = self.FedExing_first_legal(parts[0], [Config.NO_OP_BUTTON, Config.MOVE_BUTTON, 0])

        mask = self.FedExing_sub_mask(observation, int(repaired[0]))
        for idx in range(1, len(self.label_sizes) - 1):
            if mask[idx] <= 0:
                continue
            if not self.FedExing_is_choice_legal(parts[idx], repaired[idx]):
                repaired[idx] = self.FedExing_first_legal(parts[idx], [Config.ACTION_CENTER, 7, 9, 15, 1])

        if mask[-1] > 0:
            target_mask = parts[-1][int(repaired[0])]
            if not self.FedExing_is_choice_legal(target_mask, repaired[-1]):
                repaired[-1] = self.FedExing_first_legal(
                    target_mask,
                    [
                        Config.TARGET_ENEMY_HERO,
                        Config.TARGET_TOWER,
                        Config.TARGET_SOLDIER_START,
                        Config.TARGET_NONE,
                        Config.TARGET_SELF,
                        Config.TARGET_MONSTER,
                    ],
                )

        return (repaired * mask).astype(np.int32).tolist()

    def FedExing_apply_sub_mask(self, observation: dict, action: np.ndarray) -> np.ndarray:
        return action * self.FedExing_sub_mask(observation, int(action[0]))

    @staticmethod
    def FedExing_is_choice_legal(mask: np.ndarray, index: int) -> bool:
        return 0 <= int(index) < mask.size and bool(mask[int(index)] > 0)

    @staticmethod
    def FedExing_first_legal(mask: np.ndarray, preferred: Iterable[int]) -> int:
        for index in preferred:
            if 0 <= int(index) < mask.size and mask[int(index)] > 0:
                return int(index)
        legal_indexes = np.flatnonzero(mask > 0)
        return int(legal_indexes[0]) if legal_indexes.size else 0


class FedExingHeuristicPolicy:
    """A hand-written 1v1 baseline built around lane control and safe pushes."""

    def __init__(self):
        self.repairer = FedExingActionRepair()
        self.selected_summoner_skill = Config.SUMMONER_FLASH

    def FedExing_set_summoner_skill(self, skill_id: int):
        self.selected_summoner_skill = skill_id

    def FedExing_select_action(self, observation: dict, state: FedExingParsedState) -> list[int]:
        if not state.my_hero.alive:
            return self.repairer.FedExing_repair(observation, Config.DEFAULT_ACTION)

        my_hp = state.my_hero.hp_ratio
        enemy_visible = state.enemy_hero.alive and state.enemy_hero.position is not None
        enemy_dist = FedExing_distance(state.my_hero.position, state.enemy_hero.position)

        if my_hp < 0.42:
            heal = self.FedExing_candidate(observation, self.FedExing_heal())
            if heal is not None:
                return heal

        if my_hp < 0.28 and enemy_visible and enemy_dist < 8500:
            escape = self.FedExing_escape_action(observation, state)
            if escape is not None:
                return escape

        if enemy_visible:
            punish = self.FedExing_duel_action(observation, state, enemy_dist)
            if punish is not None:
                return punish

        soldier_action = self.FedExing_farm_or_hold_lane(observation, state)
        if soldier_action is not None:
            return soldier_action

        tower_action = self.FedExing_push_tower(observation, state)
        if tower_action is not None:
            return tower_action

        crab_action = self.FedExing_take_neutral(observation, state)
        if crab_action is not None:
            return crab_action

        return self.FedExing_move_to_objective(observation, state)

    def FedExing_duel_action(
        self,
        observation: dict,
        state: FedExingParsedState,
        enemy_dist: float,
    ) -> Optional[list[int]]:
        enemy_low = state.enemy_hero.hp_ratio < 0.36
        close = enemy_dist < 7200

        if enemy_low and close:
            for button in (
                Config.SKILL_3_BUTTON,
                Config.SKILL_1_BUTTON,
                Config.SKILL_2_BUTTON,
                Config.SUMMONER_BUTTON,
                Config.NORMAL_ATTACK_BUTTON,
            ):
                action = self.FedExing_targeted_button(observation, button, Config.TARGET_ENEMY_HERO)
                if action is not None:
                    return action

        if close:
            for button in (Config.SKILL_1_BUTTON, Config.SKILL_3_BUTTON, Config.SKILL_2_BUTTON):
                action = self.FedExing_targeted_button(observation, button, Config.TARGET_ENEMY_HERO)
                if action is not None:
                    return action
            return self.FedExing_targeted_button(observation, Config.NORMAL_ATTACK_BUTTON, Config.TARGET_ENEMY_HERO)

        if enemy_dist < 12000:
            for button in (Config.SKILL_3_BUTTON, Config.SKILL_1_BUTTON):
                action = self.FedExing_targeted_button(observation, button, Config.TARGET_ENEMY_HERO)
                if action is not None:
                    return action

        return self.FedExing_move(observation, state.my_hero.position, state.enemy_hero.position)

    def FedExing_farm_or_hold_lane(self, observation: dict, state: FedExingParsedState) -> Optional[list[int]]:
        if not state.enemy_soldiers:
            return None

        soldiers = sorted(
            [unit for unit in state.enemy_soldiers if unit.alive and unit.position is not None],
            key=lambda unit: (FedExing_distance(state.my_hero.position, unit.position), unit.hp_ratio),
        )
        if not soldiers:
            return None

        nearest = soldiers[0]
        dist = FedExing_distance(state.my_hero.position, nearest.position)
        target_index = Config.TARGET_SOLDIER_START

        if dist > 6800:
            return self.FedExing_move(observation, state.my_hero.position, nearest.position)

        if len(soldiers) >= 2:
            action = self.FedExing_targeted_button(observation, Config.SKILL_1_BUTTON, target_index)
            if action is not None:
                return action

        return self.FedExing_targeted_button(observation, Config.NORMAL_ATTACK_BUTTON, target_index)

    def FedExing_push_tower(self, observation: dict, state: FedExingParsedState) -> Optional[list[int]]:
        tower = state.enemy_tower
        if not tower.alive or tower.position is None:
            return None

        dist = FedExing_distance(state.my_hero.position, tower.position)
        if dist > 7800:
            return self.FedExing_move(observation, state.my_hero.position, tower.position)

        if state.my_hero.hp_ratio < 0.36 and len(state.own_soldiers) == 0:
            return self.FedExing_escape_action(observation, state)

        for button in (Config.NORMAL_ATTACK_BUTTON, Config.SKILL_1_BUTTON, Config.SKILL_3_BUTTON):
            action = self.FedExing_targeted_button(observation, button, Config.TARGET_TOWER)
            if action is not None:
                return action
        return None

    def FedExing_take_neutral(self, observation: dict, state: FedExingParsedState) -> Optional[list[int]]:
        crab = state.river_crab
        if not crab.alive or crab.position is None or state.my_hero.hp_ratio < 0.5:
            return None

        dist = FedExing_distance(state.my_hero.position, crab.position)
        if dist > 6200:
            return self.FedExing_move(observation, state.my_hero.position, crab.position)
        return self.FedExing_targeted_button(observation, Config.NORMAL_ATTACK_BUTTON, Config.TARGET_MONSTER)

    def FedExing_escape_action(self, observation: dict, state: FedExingParsedState) -> Optional[list[int]]:
        if self.selected_summoner_skill in (Config.SUMMONER_FLASH, Config.SUMMONER_SPRINT):
            action = self.FedExing_candidate(
                observation,
                self.FedExing_button(Config.SUMMONER_BUTTON, target=Config.TARGET_NONE),
            )
            if action is not None:
                return action

        if state.own_spring.position is not None:
            return self.FedExing_move(observation, state.my_hero.position, state.own_spring.position)
        if state.own_tower.position is not None:
            return self.FedExing_move(observation, state.my_hero.position, state.own_tower.position)
        if state.enemy_hero.position is not None and state.my_hero.position is not None:
            away = state.my_hero.position + (state.my_hero.position - state.enemy_hero.position)
            return self.FedExing_move(observation, state.my_hero.position, away)
        return self.FedExing_candidate(observation, Config.DEFAULT_ACTION)

    def FedExing_move_to_objective(self, observation: dict, state: FedExingParsedState) -> list[int]:
        if state.enemy_tower.position is not None:
            action = self.FedExing_move(observation, state.my_hero.position, state.enemy_tower.position)
            if action is not None:
                return action
        return self.FedExing_move(observation, state.my_hero.position, np.asarray([0.0, 0.0], dtype=np.float32))

    def FedExing_heal(self) -> list[int]:
        return self.FedExing_button(Config.RECOVER_BUTTON, target=Config.TARGET_SELF)

    def FedExing_targeted_button(self, observation: dict, button: int, target: int) -> Optional[list[int]]:
        action = self.FedExing_button(
            button,
            skill=(Config.ACTION_CENTER, Config.ACTION_CENTER),
            target=target,
        )
        return self.FedExing_candidate(observation, action, target)

    def FedExing_move(
        self,
        observation: dict,
        current: Optional[np.ndarray],
        target: Optional[np.ndarray],
    ) -> list[int]:
        move = FedExing_direction_to_grid(current, target)
        move_action = self.FedExing_button(Config.MOVE_BUTTON, move=move)
        return self.FedExing_candidate(observation, move_action) or self.FedExing_candidate(
            observation,
            Config.DEFAULT_ACTION,
        )

    def FedExing_candidate(
        self,
        observation: dict,
        action: Iterable[int],
        required_target: Optional[int] = None,
    ) -> Optional[list[int]]:
        action = list(action)
        requested_button = int(action[0])
        fixed = self.repairer.FedExing_repair(observation, action)
        if fixed[0] != requested_button:
            return None

        mask = self.repairer.FedExing_sub_mask(observation, requested_button)
        if required_target is not None and mask[-1] > 0 and fixed[-1] != required_target:
            return None
        return fixed

    @staticmethod
    def FedExing_button(
        button: int,
        move=(Config.ACTION_CENTER, Config.ACTION_CENTER),
        skill=(Config.ACTION_CENTER, Config.ACTION_CENTER),
        target=Config.TARGET_NONE,
    ) -> list[int]:
        return [int(button), int(move[0]), int(move[1]), int(skill[0]), int(skill[1]), int(target)]


class FedExingAgent(BaseAgent):
    def __init__(self, agent_type="player", device=None, logger=None, monitor=None):
        super().__init__(agent_type, device, logger, monitor)
        self.cur_model_name = ""
        self.device = device
        self.model = FedExingModel().to(self.device)
        self.model = self.model.to(memory_format=torch.channels_last)

        self.hero_camp = 0
        self.player_id = 0
        self.game_id = None
        self.lstm_cell = np.zeros(1, dtype=np.float32)
        self.lstm_hidden = np.zeros(1, dtype=np.float32)

        self.logger = logger
        self.monitor = monitor
        self.algorithm = FedExingAlgorithm(self.model, self.device, self.logger, self.monitor)
        self.policy = FedExingHeuristicPolicy()
        self._selected_skills: dict[int, int] = {}
        self._last_observation: Optional[dict] = None
        self._last_state: Optional[FedExingParsedState] = None

    def reset(self, observation):
        return self.FedExing_reset(observation)

    def FedExing_reset(self, observation):
        self.hero_camp = FedExing_camp_index(observation.get("camp", observation.get("player_camp", 0)))
        self.player_id = int(observation.get("player_id", 0) or 0)
        self.game_id = observation.get("env_id", observation.get("game_id"))
        state = FedExing_parse_state(observation, self.hero_camp, self.player_id)
        selected = self._selected_skills.get(state.my_hero.config_id, Config.SUMMONER_FLASH)
        self.policy.FedExing_set_summoner_skill(selected)

    def init_config(self, config_data):
        return self.FedExing_init_config(config_data)

    def FedExing_init_config(self, config_data):
        my_heroes = config_data.get("my_heroes", [])
        opponent_heroes = config_data.get("opponent_heroes", [])
        opponent_hero = opponent_heroes[0] if opponent_heroes else None
        selected = {}
        for hero_id in my_heroes:
            selected[hero_id] = self.FedExing_choose_summoner_skill(hero_id, opponent_hero)
        self._selected_skills.update(selected)
        return selected

    def FedExing_choose_summoner_skill(self, hero_id: int, opponent_hero_id: Optional[int]) -> int:
        if hero_id == Config.HERO_DIRENJIE and opponent_hero_id == Config.HERO_LUBAN:
            return Config.SUMMONER_SPRINT
        return Config.SUMMONER_FLASH

    def FedExing_model_inference(self, list_obs_data):
        action = self.policy.FedExing_select_action(self._last_observation, self._last_state)
        act_data = ActData(
            action=action,
            d_action=action,
            prob=[1.0],
            d_prob=[1.0],
            value=np.zeros(1, dtype=np.float32),
            lstm_cell=self.lstm_cell,
            lstm_hidden=self.lstm_hidden,
        )
        return [act_data for _ in list_obs_data]

    def predict(self, observation):
        return self.FedExing_predict(observation)

    def FedExing_predict(self, observation):
        obs_data = self.FedExing_observation_process(observation)
        act_data = self.FedExing_model_inference([obs_data])[0]
        self.FedExing_update_status(obs_data, act_data)
        return self.FedExing_action_process(observation, act_data, True)

    def exploit(self, observation):
        return self.FedExing_exploit(observation)

    def FedExing_exploit(self, observation):
        obs_data = self.FedExing_observation_process(observation)
        act_data = self.FedExing_model_inference([obs_data])[0]
        self.FedExing_update_status(obs_data, act_data)
        return self.FedExing_action_process(observation, act_data, False)

    def observation_process(self, observation):
        return self.FedExing_observation_process(observation)

    def FedExing_observation_process(self, observation):
        self._last_observation = observation
        self._last_state = FedExing_parse_state(observation, self.hero_camp, self.player_id)
        feature = self.FedExing_state_feature(self._last_state)
        return ObsData(
            feature=feature,
            legal_action=observation.get("legal_action", []),
            lstm_cell=self.lstm_cell,
            lstm_hidden=self.lstm_hidden,
        )

    def action_process(self, observation, act_data, is_stochastic):
        return self.FedExing_action_process(observation, act_data, is_stochastic)

    def FedExing_action_process(self, observation, act_data, is_stochastic):
        action = act_data.action if is_stochastic else act_data.d_action
        return self.policy.repairer.FedExing_repair(observation, action)

    def learn(self, list_sample_data):
        return self.FedExing_learn(list_sample_data)

    def FedExing_learn(self, list_sample_data):
        return self.algorithm.FedExing_learn(list_sample_data)

    def save_model(self, path=None, id="1"):
        return self.FedExing_save_model(path, id)

    def FedExing_save_model(self, path=None, id="1"):
        if path is None:
            if self.logger:
                self.logger.info("agent_diy has no trainable checkpoint to save")
            return
        os.makedirs(path, exist_ok=True)
        model_file_path = f"{path}/model.ckpt-{str(id)}.pkl"
        torch.save(self.model.state_dict(), model_file_path)
        if self.logger:
            self.logger.info(f"save model {model_file_path} successfully")

    def load_model(self, path=None, id="1"):
        return self.FedExing_load_model(path, id)

    def FedExing_load_model(self, path=None, id="1"):
        if path is None:
            return
        model_file_path = f"{path}/model.ckpt-{str(id)}.pkl"
        if self.cur_model_name == model_file_path:
            if self.logger:
                self.logger.info(f"current model is {model_file_path}, so skip load model")
            return
        if not os.path.exists(model_file_path):
            if self.logger:
                self.logger.info(f"checkpoint {model_file_path} not found; rule policy continues without it")
            return
        self.model.load_state_dict(torch.load(model_file_path, map_location=self.device))
        self.cur_model_name = model_file_path
        if self.logger:
            self.logger.info(f"load model {model_file_path} successfully")

    def load_opponent_agent(self, id="1"):
        return self.FedExing_load_opponent_agent(id)

    def FedExing_load_opponent_agent(self, id="1"):
        return None

    def update_status(self, obs_data, act_data):
        return self.FedExing_update_status(obs_data, act_data)

    def FedExing_update_status(self, obs_data, act_data):
        self.obs_data = obs_data
        self.act_data = act_data
        self.lstm_cell = act_data.lstm_cell
        self.lstm_hidden = act_data.lstm_hidden

    @staticmethod
    def FedExing_state_feature(state: FedExingParsedState) -> list[float]:
        return [
            float(state.frame_no),
            float(state.camp),
            state.my_hero.hp_ratio,
            state.enemy_hero.hp_ratio if state.enemy_hero.alive else 0.0,
            FedExing_safe_distance(state.my_hero.position, state.enemy_hero.position) / 30000.0,
            FedExing_safe_distance(state.my_hero.position, state.enemy_tower.position) / 30000.0,
            float(len(state.enemy_soldiers)),
            float(len(state.own_soldiers)),
        ]


def FedExing_parse_state(observation: dict, default_camp: int, player_id: int) -> FedExingParsedState:
    frame = observation.get("frame_state", {}) or {}
    camp = FedExing_camp_index(observation.get("camp", observation.get("player_camp", default_camp)))
    player_id = int(observation.get("player_id", player_id) or 0)
    hero_states = frame.get("hero_states", []) or []
    npc_states = frame.get("npc_states", []) or []

    my_hero = FedExing_select_my_hero(hero_states, camp, player_id)
    enemy_hero = FedExing_select_enemy_hero(hero_states, camp)
    own_tower = FedExingUnitState()
    enemy_tower = FedExingUnitState()
    own_spring = FedExingUnitState()
    own_soldiers = []
    enemy_soldiers = []
    river_crab = FedExingUnitState()

    for npc in npc_states:
        unit = FedExing_unit_from_actor(npc)
        if FedExing_sub_type_matches(unit.sub_type, "ACTOR_SUB_TOWER", 21):
            if unit.camp == camp:
                own_tower = unit
            else:
                enemy_tower = unit
        elif FedExing_sub_type_matches(unit.sub_type, "ACTOR_SUB_TOWER_SPRING", 23):
            if unit.camp == camp:
                own_spring = unit
        elif FedExing_sub_type_matches(unit.sub_type, "ACTOR_SUB_SOLDIER", 11):
            if unit.camp == camp:
                own_soldiers.append(unit)
            else:
                enemy_soldiers.append(unit)
        elif unit.config_id == 6827:
            river_crab = unit

    enemy_soldiers = [unit for unit in enemy_soldiers if unit.alive]
    own_soldiers = [unit for unit in own_soldiers if unit.alive]
    enemy_soldiers.sort(key=lambda unit: FedExing_distance(my_hero.position, unit.position))
    own_soldiers.sort(key=lambda unit: FedExing_distance(my_hero.position, unit.position))

    return FedExingParsedState(
        frame_no=int(frame.get("frame_no", 0) or 0),
        camp=camp,
        player_id=player_id,
        my_hero=my_hero,
        enemy_hero=enemy_hero,
        own_tower=own_tower,
        enemy_tower=enemy_tower,
        own_spring=own_spring,
        enemy_soldiers=enemy_soldiers[:4],
        own_soldiers=own_soldiers[:4],
        river_crab=river_crab,
    )


def FedExing_select_my_hero(hero_states: Iterable[dict], camp: int, player_id: int) -> FedExingUnitState:
    candidates = []
    for hero in hero_states:
        unit = FedExing_unit_from_hero(hero)
        if unit.camp != camp:
            continue
        hero_player_id = int(FedExing_get(hero, "player_id", default=0) or 0)
        score = 1 if player_id and hero_player_id == player_id else 0
        candidates.append((score, unit))
    if not candidates:
        return FedExingUnitState(camp=camp)
    return max(candidates, key=lambda item: item[0])[1]


def FedExing_select_enemy_hero(hero_states: Iterable[dict], camp: int) -> FedExingUnitState:
    enemies = []
    for hero in hero_states:
        unit = FedExing_unit_from_hero(hero)
        if unit.camp != camp:
            enemies.append(unit)
    alive = [unit for unit in enemies if unit.alive and unit.position is not None]
    if alive:
        return alive[0]
    return enemies[0] if enemies else FedExingUnitState()


def FedExing_unit_from_hero(hero_state: dict) -> FedExingUnitState:
    return FedExing_unit_from_actor(hero_state)


def FedExing_unit_from_actor(actor_state: Any) -> FedExingUnitState:
    max_hp = int(FedExing_actor_get(actor_state, "max_hp", "maxHp", default=1) or 1)
    return FedExingUnitState(
        runtime_id=int(FedExing_actor_get(actor_state, "runtime_id", "runtimeId", default=0) or 0),
        config_id=int(FedExing_actor_get(actor_state, "config_id", "configId", default=0) or 0),
        camp=FedExing_camp_index(FedExing_actor_get(actor_state, "camp", default=-1)),
        hp=int(FedExing_actor_get(actor_state, "hp", default=0) or 0),
        max_hp=max(max_hp, 1),
        position=FedExing_position(FedExing_actor_get(actor_state, "location", default=None)),
        attack_range=int(FedExing_actor_get(actor_state, "attack_range", default=0) or 0),
        sub_type=FedExing_actor_get(actor_state, "sub_type", default=None),
    )


def FedExing_actor_payload(data: Any) -> dict:
    if not isinstance(data, dict):
        return {}
    nested = data.get("actor_state")
    return nested if isinstance(nested, dict) else data


def FedExing_actor_get(data: Any, *keys: str, default=None):
    if not isinstance(data, dict):
        return default
    for key in keys:
        if key in data:
            return data[key]
    nested = data.get("actor_state")
    if isinstance(nested, dict):
        for key in keys:
            if key in nested:
                return nested[key]
    return default


def FedExing_get(data: Any, *keys: str, default=None):
    if not isinstance(data, dict):
        return default
    for key in keys:
        if key in data:
            return data[key]
    return default


def FedExing_camp_index(value: Any) -> int:
    if isinstance(value, str):
        lower = value.lower()
        if "blue" in lower or lower in ("0", "camp_0"):
            return 0
        if "red" in lower or lower in ("1", "camp_1"):
            return 1
    try:
        return int(value)
    except (TypeError, ValueError):
        return -1


def FedExing_position(raw: Any) -> Optional[np.ndarray]:
    if raw is None:
        return None
    if isinstance(raw, dict):
        x = raw.get("x", raw.get("X"))
        z = raw.get("z", raw.get("Z", raw.get("y", raw.get("Y"))))
        if x is None or z is None:
            return None
        return np.asarray([float(x), float(z)], dtype=np.float32)
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        x = raw[0]
        z = raw[2] if len(raw) >= 3 else raw[1]
        return np.asarray([float(x), float(z)], dtype=np.float32)
    return None


def FedExing_sub_type_matches(value: Any, name: str, number: int) -> bool:
    if isinstance(value, str):
        return value == name or value.endswith(name)
    try:
        return int(value) == number
    except (TypeError, ValueError):
        return False


def FedExing_direction_to_grid(current: Optional[np.ndarray], target: Optional[np.ndarray]) -> tuple[int, int]:
    center = Config.ACTION_CENTER
    if current is None or target is None:
        return center, center
    delta = np.asarray(target, dtype=np.float32) - np.asarray(current, dtype=np.float32)
    span = float(np.max(np.abs(delta)))
    if span < 1e-5:
        return center, center
    scaled = np.rint(delta / span * 7.0 + center).astype(np.int32)
    scaled = np.clip(scaled, Config.ACTION_MIN, Config.ACTION_MAX)
    return int(scaled[0]), int(scaled[1])


def FedExing_distance(left: Optional[np.ndarray], right: Optional[np.ndarray]) -> float:
    if left is None or right is None:
        return math.inf
    return float(np.linalg.norm(np.asarray(left, dtype=np.float32) - np.asarray(right, dtype=np.float32)))


def FedExing_safe_distance(left: Optional[np.ndarray], right: Optional[np.ndarray]) -> float:
    dist = FedExing_distance(left, right)
    return 30000.0 if math.isinf(dist) else dist


Agent = FedExingAgent
