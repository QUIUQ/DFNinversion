import numpy as np


def propose(z, beta, block_size, rng):
    chains, dimension = z.shape
    beta = np.broadcast_to(beta, (chains,))[:, None]
    retention = np.sqrt(1.0 - beta**2)

    if block_size == dimension:
        return retention * z + beta * rng.standard_normal(z.shape)

    blocks = np.array([
        rng.choice(dimension, block_size, replace=False)
        for _ in range(chains)
    ])
    rows = np.arange(chains)[:, None]
    candidate = z.copy()
    candidate[rows, blocks] = (
        retention * z[rows, blocks]
        + beta * rng.standard_normal(blocks.shape)
    )
    return candidate


def adapt_beta(beta, accepted, iteration, target_acceptance=0.2,
               beta_min=0.01, beta_max=0.25):
    gain = 0.05 / np.sqrt(1.0 + iteration / 100.0)
    beta = beta * np.exp(gain * (accepted.astype(float) - target_acceptance))
    return np.clip(beta, beta_min, beta_max)
