"""CPU checks: baseline equivalence, block semantics, masking and resume."""
import copy
import unittest
import torch
from optimizers import build_optimizer as ordinary_optimizer
from experiments.a2.postponed_wd.optimizer import DelayedAdamW, build_optimizer


class DelayedDecayTests(unittest.TestCase):
    def test_k1_matches_adamw(self):
        torch.manual_seed(42)
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.LayerNorm(4),
                                    torch.nn.Linear(4, 2)).double()
        reference = copy.deepcopy(model)
        kwargs = dict(optimizer_name='adamw', learning_rate=.0015,
                      weight_decay=.4, beta1=.9, beta2=.95)
        opt = build_optimizer(model, interval=1, **kwargs)
        ref = ordinary_optimizer(reference, **kwargs)
        x = torch.randn(5, 3, dtype=torch.float64)
        for lr in (0., .0005, .0015, .001, .0005, .0001):
            for m, o in ((model, opt), (reference, ref)):
                for g in o.param_groups:
                    g['lr'] = lr
                o.zero_grad()
                m(x).square().mean().backward()
                o.step()
            for actual, expected in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-14)

    def test_delayed_steps_match_explicit_reference(self):
        # Nonzero gradients test shrinkage timing relative to the Adam update.
        for k in (2, 4):
            p = torch.nn.Parameter(torch.tensor([2., -3.], dtype=torch.float64))
            q = torch.nn.Parameter(p.detach().clone())
            opt = DelayedAdamW([{'params': [p], 'weight_decay': .4}],
                               interval=k, lr=.0015, betas=(.9, .95))
            ref = torch.optim.AdamW([q], lr=.0015, weight_decay=0., betas=(.9, .95))
            rates = (0., .00075, .0015, .0012, .0009, .0006, .0003)
            for i, lr in enumerate(rates):
                opt.param_groups[0]['lr'] = ref.param_groups[0]['lr'] = lr
                p.grad = q.grad = torch.tensor([.2+i*.1, -.3], dtype=torch.float64)
                boundary = (i+1) % k == 0 or i == len(rates)-1
                if boundary:
                    start = i - i % k
                    product = 1.
                    for rate in rates[start:i+1]:
                        product *= 1. - rate*.4
                    with torch.no_grad():
                        q.mul_(product)
                ref.step()
                opt.step(final_block=i == len(rates)-1)
                torch.testing.assert_close(p, q, rtol=1e-12, atol=1e-14)
            self.assertEqual(opt.param_groups[0]['pending_shrinkage'], 1.)

    def test_resume_mid_block(self):
        p = torch.nn.Parameter(torch.tensor([2.], dtype=torch.float64))
        def make(param):
            return DelayedAdamW([{'params': [param], 'weight_decay': .4}],
                                interval=4, lr=.0015)
        opt = make(p)
        for _ in range(2):
            p.grad = torch.ones_like(p)
            opt.step()
        q = torch.nn.Parameter(p.detach().clone())
        resumed = make(q)
        resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
        for i in range(5):
            for param, optimizer in ((p, opt), (q, resumed)):
                param.grad = torch.ones_like(param)
                optimizer.step(final_block=i == 4)
            torch.testing.assert_close(p, q, rtol=0, atol=0)

    def test_decay_mask(self):
        model = torch.nn.Sequential(torch.nn.Embedding(8, 3), torch.nn.Linear(3, 3),
                                    torch.nn.LayerNorm(3)).double()
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        opt = build_optimizer(model, 'adamw', .01, .4, .9, .95, interval=2)
        for p in model.parameters():
            p.grad = torch.zeros_like(p)
        opt.step()
        opt.step()
        for name, p in model.named_parameters():
            expected = before[name] * ((1-.01*.4)**2 if name == '1.weight' else 1.)
            torch.testing.assert_close(p, expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
