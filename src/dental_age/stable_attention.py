"""FP32 attention products for timm DINOv3 on the pinned pre-SDPA Torch runtime.

Keeps timm 1.0.30 EvaAttention projections, RoPE, masks, dropout and state keys.
Only QK/softmax/AV intermediates run outside FP16 autocast, as in modern
PyTorch's SDPA math backend. No parameters or random draws are added.
Reference: timm/models/eva.py, EvaAttention (timm 1.0.30).
"""
import torch
from torch.nn import functional as F
from timm.models.eva import EvaAttention
from timm.layers.attention import maybe_add_mask, resolve_self_attn_mask
from timm.layers.pos_embed_sincos import apply_rot_embed_cat


class StableEvaAttention(EvaAttention):
    def forward(self, x, rope=None, attn_mask=None, is_causal=False):
        batch, tokens, dimensions = x.shape
        gate = self.gate(x).sigmoid() if self.gate is not None else None
        if self.qkv is not None:
            if self.q_bias is None:
                qkv = self.qkv(x)
            else:
                bias = torch.cat((self.q_bias, self.k_bias, self.v_bias))
                if self.qkv_bias_separate:
                    qkv = self.qkv(x)
                    qkv += bias
                else:
                    qkv = F.linear(x, weight=self.qkv.weight, bias=bias)
            qkv = qkv.reshape(batch, tokens, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
        else:
            q = self.q_proj(x).reshape(batch, tokens, self.num_heads, -1).transpose(1, 2)
            k = self.k_proj(x).reshape(batch, tokens, self.num_heads, -1).transpose(1, 2)
            v = self.v_proj(x).reshape(batch, tokens, self.num_heads, -1).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            prefix = self.num_prefix_tokens
            half = getattr(self, "rotate_half", False)
            q = torch.cat([q[:, :, :prefix], apply_rot_embed_cat(q[:, :, prefix:], rope, half=half)], dim=2).type_as(v)
            k = torch.cat([k[:, :, :prefix], apply_rot_embed_cat(k[:, :, prefix:], rope, half=half)], dim=2).type_as(v)
        with torch.autocast(device_type=x.device.type, enabled=False):
            scores = (q.float() * self.scale) @ k.float().transpose(-2, -1)
            bias = resolve_self_attn_mask(tokens, scores, attn_mask, is_causal)
            probabilities = self.attn_drop(maybe_add_mask(scores, bias).softmax(dim=-1))
            attended = (probabilities @ v.float()).to(v.dtype)
        attended = attended.transpose(1, 2).reshape(batch, tokens, dimensions)
        attended = self.norm(attended)
        if gate is not None:
            attended = attended * gate
        return self.proj_drop(self.proj(attended))


def stabilize_dinov3_attention(model):
    changed = 0
    for module in model.modules():
        if type(module) is EvaAttention:
            # Preserve all original parameters, state_dict keys, and RNG state.
            module.__class__ = StableEvaAttention
            changed += 1
    if changed != 12:
        raise ValueError(f"Expected the pinned ViT-S/16's 12 RoPE attention blocks; found {changed}")
    model.attention_precision = "FP32 QK/softmax/AV intermediates; other operations retain baseline FP16 AMP"
    return model
