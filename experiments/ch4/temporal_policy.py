"""Causal visual directory scores used by the paired and offload probes.

Observation steps are 5, 10, ... and replacement steps are 20, 40, ....
The current observation belongs to the four-sample mean. EMA8 uses 0.8
decay per observation and starts at zero, without a prefill observation.
"""

TEMPORAL = ("H5", "Mean5", "EMA8")


def cap_quarter(scores, active):
    """Exchange at most floor(K/4) pages per head, only for positive gains."""
    import torch
    width = min(max(1, active.size(-1) // 4), scores.size(-1) - active.size(-1))
    if not width:
        return active
    low, slot = scores.gather(-1, active).topk(width, largest=False)
    high, incoming = scores.scatter(-1, active, -torch.inf).topk(width)
    return active.scatter(-1, slot, torch.where(high > low, incoming, active.gather(-1, slot)))


def observe(scores, state, name, sample, refresh):
    """Update a fixed-size tensor in place. Gates can be CUDA graph tensors.

    Return scores for ranking only on refresh. State is a running sum for
    Mean5/H5 and a running average for EMA8. No future queries are available.
    """
    if name not in TEMPORAL:
        raise ValueError("Unknown temporal policy")
    normalized = scores / scores.sum(-1, keepdims=True).clip(min=1e-18)
    if name == "EMA8":
        state[...] = state * (1 - 0.2 * sample) + normalized * (0.2 * sample)
        return state
    state[...] = state + normalized * sample
    rank = state * 0.25
    if name == "H5":
        rank = rank + normalized
    state[...] = state * (1 - 1.0 * refresh)
    return rank


class WindowRanker:
    """Four sparse directory observations and a persistent EMA per group.

    Raw observation slots are overwritten at 5,10,15,20 (modulo 20).
    No attention weights or future queries are used by this ranker.
    """
    def __init__(self, model, shape, k, device):
        import torch
        self.k = k
        self.t = torch
        self.w, self.bias = [torch.as_tensor(model[key], device=device, dtype=torch.float32)
                             for key in ("weights", "intercept")]
        self.state = {(g, j): torch.zeros(shape, device=device, dtype=torch.float32)
                      for g in range(4) for j in range(5)}

    def update(self, scores, group, step, rank=True):
        """For graph replay use device gates. Physical runs call only every 5 steps."""
        t = self.t
        phase = step % 20
        normalized = scores / scores.sum(-1, keepdim=True).clamp_min(1e-18)
        ema = self.state[group, 4]
        if isinstance(step, int):
            if step < 1 or step % 5:
                raise ValueError("Expected an observation at a positive multiple of five")
            self.state[group, (step//5-1) % 4].copy_(scores)
            ema.copy_(ema * 0.8 + normalized * 0.2)
        else:
            for j, offset in enumerate((5, 10, 15, 0)):
                value = self.state[group, j]
                value.copy_(t.where(phase == offset, scores, value))
            ema.copy_(t.where(step % 5 == 0, ema * 0.8 + normalized * 0.2, ema))
        if not rank:
            return None
        raw = t.stack([self.state[group, j] for j in range(4)])
        obs = raw / raw.sum(-1, keepdim=True).clamp_min(1e-18)
        mean = obs.mean(0)
        order = (-ema).argsort(stable=True).argsort(stable=True).float()
        freq = ((-obs).argsort(stable=True).argsort(stable=True) < self.k).float().mean(0)

        def peers(x):
            return (x.sum(-2, keepdim=True) - x) / (x.shape[-2] - 1)

        x = t.stack((obs[-1], mean, ema, obs[-1]-obs[0], obs.amax(0), raw.mean(0),
                     order / ema.size(-1), 1 / (1 + order), freq,
                     peers(mean), peers(ema), peers(freq)), dim=-1)
        return (x * self.w[group, :, None]).sum(-1) + self.bias[group, :, None]
