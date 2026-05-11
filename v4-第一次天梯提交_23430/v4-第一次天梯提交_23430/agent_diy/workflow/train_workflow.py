#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""

import itertools
import os
import random
import time

from agent_diy.conf.conf import Config
from tools.env_conf_manager import EnvConfManager
from tools.metrics_utils import get_training_metrics
from common_python.utils.workflow_disaster_recovery import handle_disaster_recovery


def workflow(envs, agents, logger=None, monitor=None, *args, **kwargs):
    return FedExing_workflow(envs, agents, logger, monitor, *args, **kwargs)


def FedExing_workflow(envs, agents, logger=None, monitor=None, *args, **kwargs):
    env = envs[0]
    agent_num = len(agents)
    env_conf_manager = EnvConfManager(
        config_path="agent_diy/conf/train_env_conf.toml",
        logger=logger,
    )
    lineup_iterator = FedExing_lineup_iterator([Config.HERO_LUBAN, Config.HERO_DIRENJIE])
    episode_cnt = 0
    last_report_time = 0.0

    while True:
        FedExing_log_training_metrics(logger)

        usr_conf, is_eval, monitor_side = env_conf_manager.update_config(next(lineup_iterator))
        if is_eval:
            FedExing_choose_eval_opponent(usr_conf, logger)
        FedExing_call_init_config(agents, usr_conf, logger)

        env_obs = env.reset(usr_conf=usr_conf)
        if handle_disaster_recovery(env_obs, logger):
            break

        observation = env_obs["observation"]
        opponent_agent = env_conf_manager.get_opponent_agent()
        do_predicts = [True] * agent_num
        for index in range(agent_num):
            if index != monitor_side and opponent_agent == "common_ai":
                do_predicts[index] = False
            agents[index].load_model(id="latest")
            agents[index].reset(observation[str(index)])

        episode_cnt += 1
        if logger:
            logger.info(f"DIY episode {episode_cnt} start, eval={is_eval}, usr_conf={usr_conf}")

        while True:
            actions = [Config.DEFAULT_ACTION.copy() for _ in range(agent_num)]
            for index, agent in enumerate(agents):
                if not do_predicts[index]:
                    continue
                if is_eval:
                    actions[index] = agent.exploit(observation[str(index)])
                else:
                    actions[index] = agent.predict(observation[str(index)])

            env_reward, env_obs = env.step(actions)
            if handle_disaster_recovery(env_obs, logger):
                break

            frame_no = env_obs["frame_no"]
            observation = env_obs["observation"]
            terminated = env_obs["terminated"]
            truncated = env_obs["truncated"]
            is_train_test = os.environ.get("is_train_test", "False").lower() == "true"
            if terminated or truncated or (is_train_test and frame_no >= 1000):
                if logger:
                    logger.info(f"DIY episode {episode_cnt} end at frame {frame_no}, truncated={truncated}")
                now = time.time()
                if monitor and now - last_report_time >= 60:
                    monitor.put_data({os.getpid(): {"episode_cnt": episode_cnt}})
                    last_report_time = now
                break


def FedExing_lineup_iterator(hero_ids):
    lineups = list(itertools.product(hero_ids, hero_ids))
    while True:
        random.shuffle(lineups)
        for blue, red in lineups:
            yield [blue, red]


def FedExing_log_training_metrics(logger):
    training_metrics = get_training_metrics()
    if not logger or not training_metrics:
        return
    for key, value in training_metrics.items():
        logger.info(f"training_metrics {key} is {value}")


def FedExing_choose_eval_opponent(usr_conf, logger):
    eval_opponents = usr_conf["episode"].get(
        "eval_opponent_types",
        [usr_conf["episode"].get("eval_opponent_type", "common_ai")],
    )
    opponent_agent = random.choice(eval_opponents)
    usr_conf["episode"]["eval_opponent_type"] = opponent_agent
    usr_conf["episode"]["opponent_agent"] = opponent_agent
    if logger:
        logger.info(f"eval opponent selected: {opponent_agent}")


def FedExing_call_init_config(agents, usr_conf, logger):
    blue_hero_ids, red_hero_ids = FedExing_extract_hero_ids_from_usr_conf(usr_conf)
    camps = [
        ("blue_camp", blue_hero_ids, red_hero_ids),
        ("red_camp", red_hero_ids, blue_hero_ids),
    ]

    for index, agent in enumerate(agents):
        camp_key, my_heroes, opponent_heroes = camps[index]
        select_skills = agent.init_config(
            {
                "my_camp": camp_key,
                "my_heroes": my_heroes,
                "opponent_heroes": opponent_heroes,
            }
        )
        FedExing_inject_select_skills(usr_conf, camp_key, select_skills)
        if logger:
            logger.info(f"DIY agent[{index}] init_config: camp={camp_key}, select_skills={select_skills}")


def FedExing_extract_hero_ids_from_usr_conf(usr_conf):
    lineups = usr_conf.get("lineups", {})
    blue = [item["hero_id"] for item in lineups.get("blue_camp", [])]
    red = [item["hero_id"] for item in lineups.get("red_camp", [])]
    return blue, red


def FedExing_inject_select_skills(usr_conf, camp_key, select_skills):
    for hero_conf in usr_conf.get("lineups", {}).get(camp_key, []):
        hero_id = hero_conf.get("hero_id")
        if hero_id in select_skills:
            hero_conf["skill_id"] = select_skills[hero_id]
