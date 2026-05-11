#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


class FedExingAlgorithm:
    def __init__(self, model, device=None, logger=None, monitor=None):
        self.device = device
        self.model = model
        self.train_step = 0

        self.logger = logger
        self.monitor = monitor

    def learn(self, list_sample_data):
        return self.FedExing_learn(list_sample_data)

    def FedExing_learn(self, list_sample_data):
        self.train_step += 1
        result = {"train_step": self.train_step, "sample_count": len(list_sample_data or [])}
        if self.monitor:
            self.monitor.put_data({id(self): result})
        return result


Algorithm = FedExingAlgorithm
