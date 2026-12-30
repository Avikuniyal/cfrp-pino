"""Scale g so every frequency matters equally. Spec 7.3, option (a)."""

import numpy as np

from cfrp_pino.dataset.shards import shard_paths, read_shard


def example_sizes(g):
    """Return the typical size of each (panel, frequency) example."""
    return np.median(np.abs(g), axis=(2, 3))


def fit_envelope(freqs, sizes, n_bins=64):
    """Return (centers, sigma): the usual size of g in each frequency bin."""
    logf = np.log10(freqs.ravel())
    sizes = sizes.ravel()
    edges = np.linspace(logf.min(), logf.max(), n_bins + 1)
    which = np.clip(np.digitize(logf, edges) - 1, 0, n_bins - 1)
    centers = (edges[:-1] + edges[1:]) / 2
    sigma = np.array([np.median(sizes[which == b]) for b in range(n_bins)])
    return centers, sigma


def envelope_at(f, centers, sigma):
    """Return the usual size of g at any frequency f, in Hz."""
    return np.interp(np.log10(f), centers, sigma)


def spread(sizes):
    """Return how many times bigger a loud example is than a quiet one."""
    low, high = np.percentile(sizes, [5, 95])
    return high / low


if __name__ == "__main__":
    arrays, params, meta = read_shard(*shard_paths("data/shards", "1-test", 0))
    sizes = example_sizes(arrays["g"])
    centers, sigma = fit_envelope(arrays["freqs"], sizes)
    scaled = sizes / envelope_at(arrays["freqs"], centers, sigma)
    print("spread before:", round(spread(sizes), 1))
    print("spread after: ", round(spread(scaled), 1))
    print("typical size after:", round(np.median(scaled), 2))