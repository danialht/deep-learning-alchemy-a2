"""CPU simulator for Problem 3.1; no sweeps or fitted scaling laws.

Each call samples independent trajectories. Normal-distribution parameters in
 the assignment are interpreted as variances. Gradients are assigned directly
 per trajectory (never averaged across the Monte Carlo ensemble).
"""
from dataclasses import dataclass
import math

import torch


@dataclass
class SimulationResult:
    """Losses include initialization (update 0) and the final update.

    histories, when requested, have shape (updates + 1, samples, dimension).
    loss_history has shape (updates + 1, samples). All tensors are CPU float64.
    """
    config: dict
    seed: int
    initial_weights: torch.Tensor
    final_weights: torch.Tensor
    final_losses: torch.Tensor
    mean_loss_history: torch.Tensor
    loss_history: torch.Tensor | None
    weight_history: torch.Tensor | None

    @property
    def mean_final_loss(self):
        return self.final_losses.mean().item()

    @property
    def final_loss_standard_error(self):
        return (self.final_losses.std(unbiased=True) /
                math.sqrt(self.final_losses.numel())).item()


def simulate(*, batch_size, learning_rate, optimizer='sgd', total_examples=8192,
             samples=512, model='2d', sigma=1., momentum=0., beta1=.9,
             beta2=.95, epsilon=1e-8, seed=None, record_history=False):
    """Simulate N/B constant-LR updates with independent Gaussian gradients.

    Models: '2d' uses H=diag(1,10), initial variances (1,.1); 'scalar'
    uses H=(1), initial variance 2. Noise covariance is sigma**2/B * I.
    'rmsprop' means torch.optim.Adam with beta1=0, as in the assignment,
    not torch.optim.RMSprop. SGD momentum uses s <- mu*s + gradient.

    With seed=None, a fresh local RNG is seeded from system entropy on every
    call. An explicit seed intentionally reproduces the same draws. The global
    torch RNG is not modified. No weight decay, LR schedule, clipping or warmup.
    Nonfinite trajectories raise an error rather than being silently excluded.
    """
    for name, value in (('batch_size', batch_size), ('total_examples', total_examples),
                        ('samples', samples)):
        if type(value) is not int or value <= 0:
            raise ValueError(f'{name} must be a positive integer')
    if samples < 2:
        raise ValueError('samples must be at least 2 to estimate sampling error')
    if total_examples % batch_size:
        raise ValueError('batch_size must divide total_examples exactly')
    if optimizer not in ('sgd', 'adam', 'rmsprop'):
        raise ValueError('optimizer must be sgd, adam or rmsprop')
    if model not in ('2d', 'scalar'):
        raise ValueError('model must be 2d or scalar')
    for name, value in (('learning_rate', learning_rate), ('sigma', sigma)):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be finite and nonnegative')
    for name, value in (('momentum', momentum), ('beta1', beta1), ('beta2', beta2)):
        if not math.isfinite(value) or not 0 <= value < 1:
            raise ValueError(f'{name} must be in [0, 1)')
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('epsilon must be finite and positive')
    if optimizer != 'sgd' and momentum != 0:
        raise ValueError('momentum is only used by SGD; use beta1 for Adam')
    generator = torch.Generator(device='cpu')
    if seed is None:
        seed = generator.seed()
    else:
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError('seed must be an integer in [0, 2**64)')
        generator.manual_seed(seed)
    curvature = torch.tensor([1., 10.] if model == '2d' else [1.], dtype=torch.float64)
    variance = torch.tensor([1., .1] if model == '2d' else [2.], dtype=torch.float64)
    initial = torch.randn((samples, len(curvature)), generator=generator,
                          dtype=torch.float64) * variance.sqrt()
    weights = torch.nn.Parameter(initial.clone())
    effective_beta1 = 0. if optimizer == 'rmsprop' else float(beta1)
    if optimizer == 'sgd':
        opt = torch.optim.SGD([weights], lr=float(learning_rate), momentum=float(momentum),
                              weight_decay=0., dampening=0., nesterov=False, foreach=False)
    else:
        opt = torch.optim.Adam([weights], lr=float(learning_rate),
                               betas=(effective_beta1, float(beta2)), eps=float(epsilon),
                               weight_decay=0., amsgrad=False, foreach=False)
    steps = total_examples // batch_size
    means = torch.empty(steps+1, dtype=torch.float64)
    losses = torch.empty((steps+1, samples), dtype=torch.float64) if record_history else None
    history = torch.empty((steps+1, samples, len(curvature)), dtype=torch.float64) if record_history else None
    with torch.no_grad():
        for step in range(steps+1):
            current_loss = .5 * (curvature * weights.square()).sum(dim=-1)
            if not torch.isfinite(current_loss).all():
                raise FloatingPointError(f'Nonfinite loss at update {step}; no samples discarded')
            means[step] = current_loss.mean()
            if record_history:
                losses[step] = current_loss
                history[step] = weights
            if step == steps:
                break
            noise = torch.randn(weights.shape, generator=generator, dtype=torch.float64)
            weights.grad = curvature * weights + (sigma / math.sqrt(batch_size)) * noise
            opt.step()
    config = dict(batch_size=batch_size, learning_rate=learning_rate, optimizer=optimizer,
                  total_examples=total_examples, samples=samples, model=model, sigma=sigma,
                  momentum=momentum if optimizer == 'sgd' else None,
                  beta1=effective_beta1 if optimizer != 'sgd' else None,
                  beta2=beta2 if optimizer != 'sgd' else None,
                  epsilon=epsilon if optimizer != 'sgd' else None,
                  updates=steps, dtype='float64', device='cpu', record_history=record_history,
                  torch_version=str(torch.__version__))
    return SimulationResult(config, seed, initial, weights.detach().clone(),
                            current_loss.clone(), means, losses, history)
