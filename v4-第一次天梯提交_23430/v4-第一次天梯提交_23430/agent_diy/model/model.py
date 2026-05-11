#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


import torch
from torch import nn


class FedExingModel(nn.Module):
    def __init__(self):
        super(FedExingModel, self).__init__()
        self.register_buffer("policy_version", torch.zeros(1))

    def forward(self, *args, **kwargs):
        return self.FedExing_forward(*args, **kwargs)

    def FedExing_forward(self, *args, **kwargs):
        raise RuntimeError("agent_diy.Model is a placeholder; Agent uses a rule policy instead.")


Model = FedExingModel
