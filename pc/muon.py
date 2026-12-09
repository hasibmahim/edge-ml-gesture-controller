"""Muon optimizer (momentum orthogonalised by Newton-Schulz).

Muon updates 2-D weight matrices with the orthogonalised momentum, which is
cheaper to tune than AdamW for this small GRU. Biases (1-D parameters) stay on
AdamW, as in the usual Muon setup. Reference: Keller Jordan, "Muon: An
optimizer for hidden layers in neural networks" (2024).

The Newton-Schulz iteration runs in float32 so it also works on older GPUs
(GTX 1660 Ti, compute capability 7.5) that do not have native bfloat16.
"""

import torch


def zeropower_via_newtonschulz5(g, steps=5, eps=1e-7):
    """Orthogonalise a 2-D matrix with the quintic Newton-Schulz iteration."""
    if g.ndim != 2:
        raise ValueError("Muon expects a 2-D gradient")
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + eps)
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    if transposed:
        x = x.T
    return x.to(g.dtype)


class Muon(torch.optim.Optimizer):
    """Muon for 2-D parameters. Use AdamW for biases and other 1-D tensors."""

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.ndim > 2:
                    g = g.reshape(g.size(0), -1)

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(g)
                g = g.add(buf, alpha=momentum) if nesterov else buf

                g = zeropower_via_newtonschulz5(g, steps=ns_steps)
                # Same aspect-ratio scaling as the reference implementation.
                scale = max(1.0, g.size(0) / g.size(1)) ** 0.5
                p.add_(g, alpha=-lr * scale)
        return loss
