"""Scoped mixed attention using existing torch operators; not a novel CUDA kernel.

HF GPT2 upcast-attention and PyTorch math-SDPA are precedents. This module keeps
the model's weights/KV dtype (FP16 in v3.5, FP32 in v3.6) and uses FP32 QK scores/softmax with a binary causal mask.
"""
import hashlib
from pathlib import Path

BACKEND_ID = 'gpt_neox_eager_fp32_scores_binary_mask_v2'


def normalized_mask(mask, guard=None):
    import torch
    if mask is None:
        return None
    if mask.dtype == torch.bool:
        blocked = ~mask
        valid = mask.any(-1).all()
    elif not mask.dtype.is_floating_point:
        raise ValueError('Only boolean or binary additive causal masks are supported')
    else:
        blocked = (mask == torch.finfo(mask.dtype).min) | torch.isneginf(mask)
        valid = ((mask == 0) | blocked).all() & (~blocked).any(-1).all()
    if guard is None:
        if not bool(valid.item()):
            raise ValueError('Unsupported additive mask or fully masked query row')
    else:
        guard.record_mask(valid)
    return torch.where(blocked, float('-inf'), torch.zeros_like(mask,dtype=torch.float32))


def fp32_scores(query, key, scaling):
    return (query.float() @ key.float().transpose(2, 3)) * scaling


def fp32_eager_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    import torch
    scores = fp32_scores(query, key, scaling)
    mask = normalized_mask(attention_mask, getattr(module, '_specdecode_guard', None))
    if mask is not None:
        scores = scores + mask
    weights = torch.nn.functional.softmax(scores, dim=-1).to(value.dtype)
    weights = torch.nn.functional.dropout(weights, p=dropout, training=module.training)
    output = (weights @ value).transpose(1, 2).contiguous()
    return output, weights


def install(weights_kv_dtype='float16'):
    import torch
    import transformers
    import transformers.models.gpt_neox.modeling_gpt_neox as neox
    if transformers.__version__ != '5.24.1':
        raise RuntimeError('Backend is bound to Transformers5.24.1')
    torch.backends.cuda.matmul.allow_tf32 = False
    neox.eager_attention_forward = fp32_eager_attention
    return {'id': BACKEND_ID, 'sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'score_dtype': 'float32', 'weights_kv_dtype': weights_kv_dtype}
