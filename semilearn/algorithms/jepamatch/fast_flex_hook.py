"""Vectorised FlexMatch thresholding (`fast_threshold_hook: True`, the default).

USB's FlexMatchThresholdingHook.update() runs every step: it copies the whole
`selected_label` tensor (50k entries on CIFAR) to the CPU, counts it with a
Python Counter and writes `classwise_acc` one class at a time (one small GPU
copy per class). This class computes the same values with one bincount on the
GPU. Results match the original up to float rounding (the original divides in
float64 then stores float32; here the division is done in float32).
"""
import torch

from semilearn.algorithms.flexmatch.utils import FlexMatchThresholdingHook


class FastFlexMatchThresholdingHook(FlexMatchThresholdingHook):
    @torch.no_grad()
    def update(self, *args, **kwargs):
        # index 0 counts unselected samples (-1), index c+1 counts class c
        counts = torch.bincount(self.selected_label + 1, minlength=self.num_classes + 1)
        if counts.max() < self.ulb_dest_len:  # not every sample is still unselected
            denom = counts.max() if self.thresh_warmup else counts[1:].max()
            acc = counts[1:].to(torch.float32) / denom.to(torch.float32)
            self.classwise_acc = acc.to(self.classwise_acc.device, self.classwise_acc.dtype)
