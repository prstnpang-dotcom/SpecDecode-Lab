"""Shared raw-logit finite guard; GPU checks remain inside measured generation."""
import hashlib
from pathlib import Path

GUARD_ID = 'raw_logits_finite_binary_mask_gpu_flags_v2'


class FiniteLogitGuard:
    def __init__(self, models):
        self.flag = None
        self.mask_flag = None
        self.counts = {}
        self.handles = [model.register_forward_hook(self.capture(name))
                        for name, model in zip(('target', 'draft'), models)]
        for model in models:
            for module in model.modules():
                if module.__class__.__name__ == 'GPTNeoXAttention':
                    module._specdecode_guard = self

    def capture(self, name):
        def hook(module, inputs, output):
            if self.flag is None:
                return
            import torch
            self.counts[name] += 1
            self.flag.logical_and_(torch.isfinite(output.logits).all())
        return hook

    def start(self):
        import torch
        if self.flag is not None:
            raise RuntimeError('Numerical guard request state was not cleared')
        self.counts = {'target': 0, 'draft': 0}
        self.flag = torch.ones((), dtype=torch.bool, device='cuda')
        self.mask_flag = torch.ones((), dtype=torch.bool, device='cuda')

    def record_mask(self, valid):
        if self.mask_flag is None:
            if not bool(valid.item()):
                raise ValueError('Unsupported non-binary additive attention mask')
        else:
            self.mask_flag.logical_and_(valid)

    def mask_valid(self):
        return bool(self.mask_flag.item())

    def finish(self):
        return bool(self.flag.item())

    def stop(self):
        self.flag = None
        self.mask_flag = None

    @staticmethod
    def identity():
        return {'id': GUARD_ID, 'sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
