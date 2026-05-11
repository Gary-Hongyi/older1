#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""

class Config:
    """Minimal runtime settings for the rule-based DIY agent.

    This agent does not train a neural network, but the platform still expects
    the same discrete action layout as the learning agents.
    """

    LABEL_SIZE_LIST = [12, 16, 16, 16, 16, 9]
    LEGAL_ACTION_SIZE_LIST = LABEL_SIZE_LIST.copy()
    LEGAL_ACTION_SIZE_LIST[-1] = LABEL_SIZE_LIST[0] * LABEL_SIZE_LIST[-1]

    DEFAULT_ACTION = [1, 15, 15, 15, 15, 0]
    NO_OP_BUTTON = 1
    MOVE_BUTTON = 2
    NORMAL_ATTACK_BUTTON = 3
    SKILL_1_BUTTON = 4
    SKILL_2_BUTTON = 5
    SKILL_3_BUTTON = 6
    RECOVER_BUTTON = 7
    SUMMONER_BUTTON = 8
    RECALL_BUTTON = 9

    TARGET_NONE = 0
    TARGET_ENEMY_HERO = 1
    TARGET_SELF = 2
    TARGET_SOLDIER_START = 3
    TARGET_TOWER = 7
    TARGET_MONSTER = 8

    ACTION_CENTER = 8
    ACTION_MIN = 0
    ACTION_MAX = 15

    HERO_LUBAN = 112
    HERO_DIRENJIE = 133
    SUMMONER_FLASH = 80115
    SUMMONER_SPRINT = 80109
