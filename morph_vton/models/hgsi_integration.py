"""v004 spatial SSA garment refinement for MorphVTONPipeline reference attention."""
from contextlib import contextmanager
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from diffusers.models.attention import BasicTransformerBlock

from .hgsi import SpatialScaleWiseSemanticAlignmentV004


class SSABankV004(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        self.architecture = dict(architecture)
        self.adapters = nn.ModuleDict()
        self.layer_names = []
        self.calls = {}
        self.enabled = True
        self.gate = 1.0
        self.distill_enabled = False
        self._distill_terms = []
        self.probe_layer = None
        self.probe_enabled = False
        self.probe_map = None
        self.probe_shape = None

    def reset_counts(self):
        self.calls = {name: 0 for name in self.layer_names}

    def set_transition(self, gate, distill_enabled):
        if not 0.0 <= gate <= 1.0:
            raise ValueError("SSA transition gate must be in [0, 1]")
        self.gate = float(gate)
        self.distill_enabled = bool(distill_enabled)

    def clear_distill(self):
        self._distill_terms.clear()

    def pop_distill_loss(self, device):
        if not self._distill_terms:
            return torch.zeros((), device=device)
        result = torch.stack(self._distill_terms).mean()
        self._distill_terms.clear()
        return result

    def start_probe(self, layer):
        if layer not in self.layer_names:
            raise ValueError(f"Unknown probe layer: {layer}")
        self.probe_layer = layer
        self.probe_map = None
        self.probe_shape = None
        self.probe_enabled = True

    def stop_probe(self):
        self.probe_enabled = False
        result = self.probe_map
        shape = self.probe_shape
        self.probe_map = None
        self.probe_shape = None
        return result, shape

    @contextmanager
    def disabled(self):
        previous = self.enabled
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = previous


def _capture_probe(attn, hidden_states, student_context, cloth_start, cloth_count):
    query = attn.to_q(hidden_states)
    key = attn.to_k(student_context)
    query = attn.head_to_batch_dim(query)
    key = attn.head_to_batch_dim(key)
    probabilities = attn.get_attention_scores(query, key, None)
    batch = hidden_states.shape[0]
    probabilities = probabilities.view(
        batch, attn.heads, hidden_states.shape[1], student_context.shape[1]
    )
    return probabilities[..., cloth_start:cloth_start + cloth_count].sum(-1).mean(1)


def attach_ssa_v004(unet, architecture):
    if hasattr(unet, "ssa_v004"):
        raise RuntimeError("SSA v004 already attached")
    bank = SSABankV004(architecture)
    targets = [
        (name, module)
        for name, module in unet.named_modules()
        if isinstance(module, BasicTransformerBlock)
        and any(name.startswith(prefix) for prefix in architecture["target_prefixes"])
    ]
    if not targets:
        raise ValueError("No BasicTransformerBlock matched target_prefixes")

    for name, block in targets:
        channels = block.norm1.normalized_shape[0]
        count = architecture["queries_by_channels"].get(str(channels))
        if count is None:
            raise ValueError(f"Missing query count for channel width {channels}")
        key = name.replace(".", "__")
        bank.adapters[key] = SpatialScaleWiseSemanticAlignmentV004(
            channels, architecture["inner_dim"], architecture["num_heads"], count
        )
        bank.layer_names.append(name)
        attn = block.attn1
        original_forward = attn.forward

        def attention_forward(
            self,
            hidden_states,
            encoder_hidden_states=None,
            attention_mask=None,
            *args,
            _name=name,
            _key=key,
            _original=original_forward,
            **kwargs,
        ):
            context = encoder_hidden_states
            if not bank.enabled or context is None or context.shape[1] == hidden_states.shape[1]:
                return _original(
                    hidden_states,
                    encoder_hidden_states=context,
                    attention_mask=attention_mask,
                    *args,
                    **kwargs,
                )
            if context.shape[0] != hidden_states.shape[0] or context.shape[1] < hidden_states.shape[1]:
                raise ValueError(f"Invalid reference context at {_name}")

            person_context = context[:, :hidden_states.shape[1]]
            reference = context[:, hidden_states.shape[1]:]
            refined_reference = bank.adapters[_key](reference, hidden_states)
            if refined_reference.shape != reference.shape:
                raise RuntimeError(
                    f"v004 must preserve reference token geometry at {_name}: "
                    f"{tuple(reference.shape)} -> {tuple(refined_reference.shape)}"
                )
            # gate=0 is the exact MorphVTONPipeline reference context; gate=1 uses
            # the full spatial SSA refinement without changing token geometry.
            aligned_reference = reference.lerp(refined_reference, bank.gate)
            student_context = torch.cat([person_context, aligned_reference], dim=1)
            student = _original(
                hidden_states,
                encoder_hidden_states=student_context,
                attention_mask=attention_mask,
                *args,
                **kwargs,
            )

            if bank.distill_enabled and torch.is_grad_enabled():
                with torch.no_grad():
                    teacher = _original(
                        hidden_states.detach(),
                        encoder_hidden_states=context.detach(),
                        attention_mask=attention_mask,
                        *args,
                        **kwargs,
                    )
                student_norm = F.layer_norm(student.float(), (student.shape[-1],))
                teacher_norm = F.layer_norm(teacher.float(), (teacher.shape[-1],))
                bank._distill_terms.append(F.mse_loss(student_norm, teacher_norm))

            if bank.probe_enabled and bank.probe_layer == _name:
                with torch.no_grad():
                    bank.probe_map = _capture_probe(
                        self,
                        hidden_states.detach(),
                        student_context.detach(),
                        hidden_states.shape[1],
                        refined_reference.shape[1],
                    ).cpu()
                    bank.probe_shape = (
                        hidden_states.shape[1],
                        refined_reference.shape[1],
                    )
            bank.calls[_name] += 1
            return student

        attn.forward = MethodType(attention_forward, attn)

    bank.reset_counts()
    unet.add_module("ssa_v004", bank)
    return bank
