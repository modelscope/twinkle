# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations


class ScheduleShapeGuardMixin:
    # Keep the schedule horizon out of state_dict so a resume rebuilt with a new max_steps keeps its
    # own construction spec; last_epoch/base_lrs still round-trip.
    _SHAPE_KEYS = ('num_training_steps', 'num_warmup_steps', 'num_cycles')

    def state_dict(self):
        sd = super().state_dict()
        for k in self._SHAPE_KEYS:
            sd.pop(k, None)
        return sd

    def load_state_dict(self, state_dict):
        super().load_state_dict({k: v for k, v in state_dict.items() if k not in self._SHAPE_KEYS})
        # Keeping the shape out of state_dict is only half of honouring the new horizon: the saved
        # _last_lr and the optimizer's own lr still belong to the OLD schedule. A finished cosine
        # saves 0 there, so the first resumed update would run at lr 0 and waste an optimizer step,
        # then skip one index. Re-apply the live lambda at the restored progress point; an unchanged
        # horizon recomputes exactly the saved values, so crash recovery is untouched.
        lrs = [base_lr * fn(self.last_epoch) for fn, base_lr in zip(self.lr_lambdas, self.base_lrs)]
        self._last_lr = lrs
        for group, lr in zip(self.optimizer.param_groups, lrs):
            group['lr'] = lr
