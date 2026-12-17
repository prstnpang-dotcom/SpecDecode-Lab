"""Numerical repair using existing PyTorch ops, adapted from HF GPTNeoX eager attention.

Upstream: Transformers5.24.1, Apache-2.0. Fused-alpha baddbmm has a historical
GPTNeoX precedent (HF4.44.2 _attn). This is not a novel algorithm or CUDA kernel.
"""
import hashlib
from pathlib import Path

BACKEND_ID = 'gpt_neox_eager_fused_scale_baddbmm_v1'


def scaled_qk(query, key, scaling):
    import torch
    batch, heads, query_length, head_size = query.shape
    key_length = key.shape[-2]
    queries = query.reshape(batch * heads, query_length, head_size)
    keys = key.reshape(batch * heads, key_length, head_size).transpose(1, 2)
    empty = torch.empty(batch * heads, query_length, key_length, dtype=query.dtype, device=query.device)
    return torch.baddbmm(empty, queries, keys, beta=0, alpha=scaling).reshape(batch, heads, query_length, key_length)


def fused_eager_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    import torch
    scores = scaled_qk(query, key, scaling)
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = torch.nn.functional.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    weights = torch.nn.functional.dropout(weights, p=dropout, training=module.training)
    output = torch.matmul(weights, value).transpose(1, 2).contiguous()
    return output, weights


def install():
    import transformers
    import transformers.models.gpt_neox.modeling_gpt_neox as neox
    if transformers.__version__ != '5.24.1':
        raise RuntimeError('Repair is bound to Transformers5.24.1')
    neox.eager_attention_forward = fused_eager_attention
    return {'id': BACKEND_ID, 'sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
