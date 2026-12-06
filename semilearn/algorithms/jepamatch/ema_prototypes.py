"""EMA class centres for JEPAMatch (`proto_mode: ema`, the default).

Adaptive SIGReg centres each confident sample on the mean of its pseudo-class.
Taken from one batch, this mean is noisy: with 100 classes most classes have only
0-2 confident samples per batch, and a lone sample is centred on itself.

This bank keeps one centre per class and updates it with momentum m:

    mu_c <- m * mu_c + (1 - m) * batch_mean_c      (classes present in the batch)

A class seen for the first time takes its batch mean. The bank is read before the
batch is added, and it never carries gradients. Single GPU only (batch means are
not all-reduced across processes).
"""
import torch


class EMAPrototypes:
    def __init__(self, num_classes, dim, momentum=0.99, device=None):
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}")
        self.num_classes = int(num_classes)
        self.dim = int(dim)
        self.momentum = float(momentum)
        self.means = torch.zeros(self.num_classes, self.dim, device=device)
        self.initialized = torch.zeros(self.num_classes, dtype=torch.bool, device=device)
        self.num_updates = torch.zeros(self.num_classes, dtype=torch.long, device=device)

    @property
    def device(self):
        return self.means.device

    def to(self, device):
        self.means = self.means.to(device)
        self.initialized = self.initialized.to(device)
        self.num_updates = self.num_updates.to(device)
        return self

    @torch.no_grad()
    def update(self, batch_means, present):
        """batch_means: (C, D) per-class batch means; present: (C,) bool, classes seen in this batch."""
        if batch_means.shape != self.means.shape:
            raise ValueError(f"expected batch_means of shape {tuple(self.means.shape)}, got {tuple(batch_means.shape)}")
        if batch_means.device != self.means.device:
            self.to(batch_means.device)
        batch_means = batch_means.detach().to(self.means.dtype)
        present = present.bool()
        new = present & ~self.initialized
        old = present & self.initialized
        m = self.momentum
        self.means[new] = batch_means[new]
        self.means[old] = m * self.means[old] + (1.0 - m) * batch_means[old]
        self.initialized |= present
        self.num_updates += present.long()

    @torch.no_grad()
    def lookup(self, labels, fallback=None):
        """Centroids for `labels` (N,). Rows whose class is not in the bank yet take
        the matching row of `fallback` (N, D) if given, else zeros."""
        if labels.device != self.means.device:
            self.to(labels.device)
        labels = labels.long()
        centers = self.means[labels]
        if fallback is not None:
            ok = self.initialized[labels].unsqueeze(-1)
            centers = torch.where(ok, centers, fallback.detach().to(centers.dtype))
        return centers

    def state_dict(self):
        return {
            "means": self.means.detach().cpu(),
            "initialized": self.initialized.cpu(),
            "num_updates": self.num_updates.cpu(),
            "momentum": self.momentum,
        }

    def load_state_dict(self, state):
        device = self.means.device
        self.means = state["means"].to(device)
        self.initialized = state["initialized"].to(device)
        self.num_updates = state["num_updates"].to(device)
        self.momentum = float(state.get("momentum", self.momentum))
