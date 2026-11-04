from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn


class EMATeacher:
    """Track a slowly moving copy of the student parameters."""

    def __init__(self, student: nn.Module, momentum: float) -> None:
        if not 0.0 <= momentum < 1.0:
            raise ValueError("EMA momentum must be in [0, 1)")
        self.model = deepcopy(student)
        self.momentum = momentum
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, student: nn.Module) -> None:
        student_state = dict(student.named_parameters())
        for name, teacher_parameter in self.model.named_parameters():
            teacher_parameter.mul_(self.momentum).add_(
                student_state[name].detach(), alpha=1.0 - self.momentum
            )
        student_buffers = dict(student.named_buffers())
        for name, teacher_buffer in self.model.named_buffers():
            if name in student_buffers:
                teacher_buffer.copy_(student_buffers[name])
