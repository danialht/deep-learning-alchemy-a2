"""Explicit blockwise AdamW decay, isolated from the course optimizer."""
import math
import torch
from optimizers import ADAMW_EPSILON, build_masked_weight_decay_parameter_groups


class DelayedAdamW(torch.optim.AdamW):
    """Shrink before the boundary update; checkpoint pending products with groups.

    All decayed parameters must receive gradients at every update, as in the
    assignment model. A final short block is flushed before its last update.
    """

    def __init__(self, groups, *, interval, **kwargs):
        if type(interval) is not int or interval < 1:
            raise ValueError('interval must be a positive integer')
        groups = [dict(group) for group in groups]
        for group in groups:
            decay = float(group.get('weight_decay', 0.))
            if not math.isfinite(decay) or decay < 0:
                raise ValueError('weight decay must be finite and nonnegative')
            group.update(weight_decay=0., delayed_decay=decay,
                         decay_interval=interval, pending_shrinkage=1., block_updates=0)
        super().__init__(groups, weight_decay=0., **kwargs)

    @torch.no_grad()
    def step(self, closure=None, *, final_block=False):
        if closure is not None:
            raise ValueError('Closures are not supported by this experimental optimizer')
        # Validate all groups before changing any parameters or pending products.
        for group in self.param_groups:
            if group['weight_decay'] != 0:
                raise ValueError('Built-in AdamW decay must remain disabled')
            factor = 1. - float(group['lr']) * group['delayed_decay']
            if not math.isfinite(factor) or factor <= 0:
                raise ValueError('Each shrinkage factor must be finite and positive')
            if group['delayed_decay'] and any(p.grad is None for p in group['params']):
                raise ValueError('Every decayed parameter must have a gradient')
        for group in self.param_groups:
            group['pending_shrinkage'] *= 1. - float(group['lr']) * group['delayed_decay']
            group['block_updates'] += 1
            if group['block_updates'] == group['decay_interval'] or final_block:
                if group['delayed_decay']:
                    for parameter in group['params']:
                        parameter.mul_(group['pending_shrinkage'])
                group['pending_shrinkage'] = 1.
                group['block_updates'] = 0
        return super().step()


def build_optimizer(model, optimizer_name, learning_rate, weight_decay, beta1, beta2,
                    interval=1):
    if optimizer_name != 'adamw':
        raise ValueError('The postponed-decay experiment requires AdamW')
    groups = build_masked_weight_decay_parameter_groups(model, weight_decay)
    kwargs = dict(lr=learning_rate, betas=(beta1, beta2), eps=ADAMW_EPSILON)
    if any(p.is_cuda for group in groups for p in group['params']):
        kwargs['fused'] = True
    return DelayedAdamW(groups, interval=interval, **kwargs)
