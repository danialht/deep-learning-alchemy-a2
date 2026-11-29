import unittest
import torch
from experiments.a2.nqm import simulate


class NQMTests(unittest.TestCase):
    def test_noiseless_sgd_closed_form(self):
        r = simulate(batch_size=4, total_examples=32, learning_rate=.02,
                     sigma=0., seed=7, record_history=True)
        factor = torch.tensor([.98, .8], dtype=torch.float64)
        torch.testing.assert_close(r.final_weights, r.initial_weights * factor**8)
        self.assertEqual(r.loss_history.shape, (9, 512))
        torch.testing.assert_close(r.loss_history[-1], r.final_losses)
        torch.testing.assert_close(r.loss_history.mean(1), r.mean_loss_history)

    def test_against_individual_torch_trajectories(self):
        # Reproduce independent draws and run each trajectory as its own optimizer.
        for name, momentum in [('sgd', .9), ('adam', 0.), ('rmsprop', 0.)]:
            r = simulate(batch_size=2, total_examples=8, samples=4, learning_rate=.03,
                         optimizer=name, momentum=momentum, seed=99)
            rng = torch.Generator().manual_seed(99)
            initial = torch.randn((4, 2), generator=rng, dtype=torch.float64)
            initial *= torch.tensor([1., .1], dtype=torch.float64).sqrt()
            noises = [torch.randn((4, 2), generator=rng, dtype=torch.float64) for _ in range(4)]
            for i in range(4):
                p = torch.nn.Parameter(initial[i].clone())
                if name == 'sgd':
                    opt = torch.optim.SGD([p], lr=.03, momentum=.9)
                else:
                    opt = torch.optim.Adam([p], lr=.03, betas=(0. if name == 'rmsprop' else .9, .95), eps=1e-8)
                for noise in noises:
                    p.grad = p.detach()*torch.tensor([1., 10.], dtype=torch.float64) + noise[i]/2**.5
                    opt.step()
                torch.testing.assert_close(r.final_weights[i], p)

    def test_scalar_initialization_and_reproducibility(self):
        args = dict(batch_size=2, total_examples=4, learning_rate=0., model='scalar', seed=3)
        r = simulate(**args)
        expected = torch.randn((512, 1), generator=torch.Generator().manual_seed(3),
                               dtype=torch.float64)*2**.5
        torch.testing.assert_close(r.final_weights, expected)
        torch.testing.assert_close(r.final_losses, .5*expected[:, 0]**2)
        torch.testing.assert_close(r.final_weights, simulate(**args).final_weights)
        self.assertIsNone(r.weight_history)

    def test_fresh_draws_and_global_rng_unchanged(self):
        before = torch.random.get_rng_state().clone()
        args = dict(batch_size=2, total_examples=2, learning_rate=.001)
        a, b = simulate(**args), simulate(**args)
        self.assertFalse(torch.equal(a.initial_weights, b.initial_weights))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_noise_variance(self):
        r = simulate(batch_size=64, total_examples=64, samples=20000,
                     learning_rate=.01, sigma=10., seed=10)
        noise = (r.initial_weights-r.final_weights)/.01-r.initial_weights*torch.tensor([1., 10.])
        torch.testing.assert_close(noise.var(0), torch.full((2,), 100/64, dtype=torch.float64), rtol=.04, atol=0)

    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            simulate(batch_size=3, learning_rate=.01)


if __name__ == '__main__':
    unittest.main()
