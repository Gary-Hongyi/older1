#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright (c) 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
9-reward-type reward manager from taichu_code, adapted for current protocol.
"""

import math
from agent_ppo.conf.conf import GameConfig


def _fedexing_get_first(data, *keys, default=0):
    for key in keys:
        if isinstance(data, dict) and key in data:
            return data[key]
    return default


def fedexing_init_calc_frame_map():
    calc_frame_map = {}
    for key, weight in GameConfig.REWARD_WEIGHT_DICT.items():
        calc_frame_map[key] = FedExingRewardStruct(weight)
    return calc_frame_map


class FedExingGameRewardManager:
    def __init__(self, main_hero_runtime_id):
        self.main_hero_player_id = main_hero_runtime_id
        self.main_hero_camp = -1
        self.m_reward_value = {}
        self.m_cur_calc_frame_map = fedexing_init_calc_frame_map()
        self.m_main_calc_frame_map = fedexing_init_calc_frame_map()
        self.m_enemy_calc_frame_map = fedexing_init_calc_frame_map()
        self.time_scale_arg = GameConfig.TIME_SCALE_ARG
        self.m_each_level_max_exp = {}
        self._win_loss_given = False
        self.init_max_exp_of_each_hero()

    def calculate_exp_sum(self, this_hero_info):
        exp_sum = 0.0
        level = max(this_hero_info.get("level", 1), 1)
        exp = this_hero_info.get("exp", 0)
        for i in range(1, level):
            exp_sum += self.m_each_level_max_exp.get(i, 0)
        exp_sum += exp
        return exp_sum

    def calculate_forward(self, main_hero, main_tower, enemy_tower):
        mp = (main_tower["location"]["x"], main_tower["location"]["z"])
        ep = (enemy_tower["location"]["x"], enemy_tower["location"]["z"])
        hp = (main_hero["location"]["x"], main_hero["location"]["z"])
        dist_h2e = math.dist(hp, ep)
        dist_m2e = math.dist(mp, ep)
        if dist_m2e <= 0:
            return 0
        if main_hero.get("hp", 0) / max(main_hero.get("max_hp", 1), 1) > 0.99 and dist_h2e > dist_m2e:
            return (dist_m2e - dist_h2e) / dist_m2e
        return 0

    def frame_data_process(self, frame_data):
        main_camp, enemy_camp = -1, -1
        for hero in frame_data.get("hero_states", []):
            if hero.get("runtime_id", hero.get("player_id")) == self.main_hero_player_id:
                main_camp = hero["camp"]
                self.main_hero_camp = main_camp
            else:
                enemy_camp = hero["camp"]
        if main_camp >= 0:
            self.set_cur_calc_frame_vec(self.m_main_calc_frame_map, frame_data, main_camp)
        if enemy_camp >= 0:
            self.set_cur_calc_frame_vec(self.m_enemy_calc_frame_map, frame_data, enemy_camp)

    def get_reward(self, frame_data, reward_dict):
        reward_dict.clear()
        frame_no = frame_data.get("frame_no", frame_data.get("frameNo", 0))
        reward_sum = 0.0
        for reward_name, reward_struct in self.m_cur_calc_frame_map.items():
            m = self.m_main_calc_frame_map[reward_name]
            e = self.m_enemy_calc_frame_map[reward_name]
            if reward_name == "hp_point":
                if m.last_frame_value == 0.0 and e.last_frame_value == 0.0:
                    reward_struct.cur_frame_value = 0
                    reward_struct.last_frame_value = 0
                elif m.last_frame_value == 0.0:
                    reward_struct.cur_frame_value = 0 - e.cur_frame_value
                    reward_struct.last_frame_value = 0 - e.last_frame_value
                elif e.last_frame_value == 0.0:
                    reward_struct.cur_frame_value = m.cur_frame_value - 0
                    reward_struct.last_frame_value = m.last_frame_value - 0
                else:
                    reward_struct.cur_frame_value = m.cur_frame_value - e.cur_frame_value
                    reward_struct.last_frame_value = m.last_frame_value - e.last_frame_value
                reward_struct.value = reward_struct.cur_frame_value - reward_struct.last_frame_value
            elif reward_name == "ep_rate":
                reward_struct.cur_frame_value = m.cur_frame_value
                reward_struct.last_frame_value = m.last_frame_value
                if reward_struct.last_frame_value > 0:
                    reward_struct.value = reward_struct.cur_frame_value - reward_struct.last_frame_value
                else:
                    reward_struct.value = 0
            elif reward_name == "exp":
                main_hero = None
                for hero in frame_data.get("hero_states", []):
                    if hero.get("runtime_id", hero.get("player_id")) == self.main_hero_player_id:
                        main_hero = hero
                if main_hero and main_hero.get("level", 1) >= 15:
                    reward_struct.value = 0
                else:
                    reward_struct.cur_frame_value = m.cur_frame_value - e.cur_frame_value
                    reward_struct.last_frame_value = m.last_frame_value - e.last_frame_value
                    reward_struct.value = reward_struct.cur_frame_value - reward_struct.last_frame_value
            elif reward_name == "forward":
                # Frame-to-frame progress delta: positive means moved closer to enemy tower.
                # 前进塑形：帧间差分，正值表示朝敌方塔推进。
                reward_struct.cur_frame_value = m.cur_frame_value
                reward_struct.last_frame_value = m.last_frame_value
                reward_struct.value = reward_struct.cur_frame_value - reward_struct.last_frame_value
                if GameConfig.REMOVE_FORWARD_AFTER is not None:
                    reward_struct.value *= (frame_no <= GameConfig.REMOVE_FORWARD_AFTER)
            elif reward_name == "last_hit":
                reward_struct.value = m.cur_frame_value
            elif reward_name == "hurt_to_hero":
                # Zero-sum frame delta with clamp to prevent reward explosion.
                # 零和帧间差分，限幅防止奖励爆炸。
                reward_struct.cur_frame_value = m.cur_frame_value - e.cur_frame_value
                reward_struct.last_frame_value = m.last_frame_value - e.last_frame_value
                raw_delta = reward_struct.cur_frame_value - reward_struct.last_frame_value
                reward_struct.value = max(-800.0, min(800.0, raw_delta))
            elif reward_name == "win_loss":
                reward_struct.value = 0.0
                if self._win_loss_given:
                    pass
                else:
                    for organ in frame_data.get("npc_states", []):
                        if organ.get("sub_type") == 21:
                            if organ.get("camp") == self.main_hero_camp:
                                if organ.get("hp", 0) <= 100:
                                    reward_struct.value = -1.0
                                    self._win_loss_given = True
                            else:
                                if organ.get("hp", 0) <= 100:
                                    reward_struct.value = 1.0
                                    self._win_loss_given = True
            else:
                reward_struct.cur_frame_value = m.cur_frame_value - e.cur_frame_value
                reward_struct.last_frame_value = m.last_frame_value - e.last_frame_value
                reward_struct.value = reward_struct.cur_frame_value - reward_struct.last_frame_value

            time_scale = 1.0
            if self.time_scale_arg > 0:
                if reward_name not in GameConfig.REWARD_WITHOUT_TIME_SCALE:
                    time_scale = math.pow(0.6, 1.0 * frame_no / self.time_scale_arg)

            reward_dict[reward_name + "_origin"] = reward_struct.value
            reward_dict[reward_name + "_weight"] = reward_struct.value * reward_struct.weight * time_scale
            reward_sum += reward_dict[reward_name + "_weight"]

        reward_dict["reward_sum"] = reward_sum

    def init_max_exp_of_each_hero(self):
        self.m_each_level_max_exp.clear()
        self.m_each_level_max_exp[1] = 160
        self.m_each_level_max_exp[2] = 298
        self.m_each_level_max_exp[3] = 446
        self.m_each_level_max_exp[4] = 524
        self.m_each_level_max_exp[5] = 613
        self.m_each_level_max_exp[6] = 713
        self.m_each_level_max_exp[7] = 825
        self.m_each_level_max_exp[8] = 950
        self.m_each_level_max_exp[9] = 1088
        self.m_each_level_max_exp[10] = 1240
        self.m_each_level_max_exp[11] = 1406
        self.m_each_level_max_exp[12] = 1585
        self.m_each_level_max_exp[13] = 1778
        self.m_each_level_max_exp[14] = 1984

    def result(self, frame_data):
        if not frame_data:
            self.m_reward_value.clear()
            for reward_name in self.m_cur_calc_frame_map:
                self.m_reward_value[reward_name + "_origin"] = 0.0
                self.m_reward_value[reward_name + "_weight"] = 0.0
            self.m_reward_value["reward_sum"] = 0.0
            return self.m_reward_value

        self.frame_data_process(frame_data)
        self.get_reward(frame_data, self.m_reward_value)
        return self.m_reward_value

    def set_cur_calc_frame_vec(self, cul_calc_frame_map, frame_data, camp):
        main_hero, enemy_hero = None, None
        for hero in frame_data.get("hero_states", []):
            if hero["camp"] == camp:
                main_hero = hero
            else:
                enemy_hero = hero

        if main_hero is None:
            return  # no hero found for this camp yet

        main_hero_hp = main_hero.get("hp", 0)
        main_hero_max_hp = max(main_hero.get("max_hp", 1), 1)
        main_hero_ep = main_hero.get("ep", 0)
        main_hero_max_ep = max(main_hero.get("max_ep", 0), 0)

        main_tower, enemy_tower = None, None
        for organ in frame_data.get("npc_states", []):
            organ_camp = organ.get("camp", 0)
            if organ.get("sub_type") == 21:
                if organ_camp == camp:
                    main_tower = organ
                else:
                    enemy_tower = organ

        for reward_name, reward_struct in cul_calc_frame_map.items():
            reward_struct.last_frame_value = reward_struct.cur_frame_value
            if reward_name == "money":
                reward_struct.cur_frame_value = _fedexing_get_first(main_hero, "money_cnt", "moneyCnt", "money")
            elif reward_name == "hp_point":
                reward_struct.cur_frame_value = math.sqrt(math.sqrt(1.0 * main_hero_hp / main_hero_max_hp))
            elif reward_name == "ep_rate":
                if main_hero_max_ep == 0 or main_hero_hp <= 0:
                    reward_struct.cur_frame_value = 0
                else:
                    reward_struct.cur_frame_value = main_hero_ep / float(main_hero_max_ep)
            elif reward_name == "kill":
                reward_struct.cur_frame_value = main_hero.get("kill_cnt", 0)
            elif reward_name == "death":
                reward_struct.cur_frame_value = main_hero.get("dead_cnt", 0)
            elif reward_name == "tower_hp_point":
                if main_tower and main_tower.get("max_hp", 0) > 0:
                    reward_struct.cur_frame_value = 1.0 * main_tower["hp"] / main_tower["max_hp"]
                else:
                    reward_struct.cur_frame_value = 0
            elif reward_name == "last_hit":
                reward_struct.cur_frame_value = 0.0
                frame_action = frame_data.get("frame_action", {})
                if frame_action and "dead_action" in frame_action:
                    for dead_action in frame_action["dead_action"]:
                        killer = dead_action.get("killer", {})
                        death = dead_action.get("death", {})
                        if killer.get("runtime_id") == main_hero.get("runtime_id") and death.get("sub_type") == 11:
                            reward_struct.cur_frame_value += 1.0
                        elif enemy_hero and killer.get("runtime_id") == enemy_hero.get("runtime_id") and death.get("sub_type") == 11:
                            reward_struct.cur_frame_value -= 1.0
            elif reward_name == "exp":
                reward_struct.cur_frame_value = self.calculate_exp_sum(main_hero)
            elif reward_name == "hurt_to_hero":
                reward_struct.cur_frame_value = _fedexing_get_first(main_hero, "total_hurt_to_hero", "totalHurtToHero")
            elif reward_name == "forward":
                if main_tower and enemy_tower:
                    reward_struct.cur_frame_value = self.calculate_forward(main_hero, main_tower, enemy_tower)
                else:
                    reward_struct.cur_frame_value = 0


class FedExingRewardStruct:
    def __init__(self, m_weight=0.0):
        self.cur_frame_value = 0.0
        self.last_frame_value = 0.0
        self.value = 0.0
        self.weight = m_weight
