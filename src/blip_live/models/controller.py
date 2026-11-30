"""Dense Qwen controller with the original LoRA and pointer-head semantics."""
from __future__ import annotations

import os
from contextlib import contextmanager

import torch

from blip_live._vendor.runtime.qwen import QwenRuntime

LORA_TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj',
                'down_proj', 'in_proj_qkv', 'in_proj_z', 'out_proj')


def configure_triton_allocator(device):
    """Provide stream-correct scratch allocation, including autograd threads."""
    import triton
    def allocate(size, alignment, stream):
        selected = torch.cuda.ExternalStream(stream, device=device) if stream is not None else torch.cuda.current_stream(device)
        with torch.cuda.stream(selected):
            buffer = torch.empty(size+alignment, dtype=torch.uint8, device=device)
            offset = (-buffer.data_ptr()) % alignment
            return buffer[offset:offset+size]
    triton.set_allocator(allocate)


def checkpoint_contexts(device):
    @contextmanager
    def context():
        # Triton's allocator is a ContextVar. Autograd recomputation may execute
        # in a different Python context from the original forward pass.
        configure_triton_allocator(device)
        yield
    return context(), context()


def language_backbone(model):
    getter = getattr(model, 'get_base_model', None)
    if callable(getter):
        model = getter()
    if not hasattr(model, 'model'):
        raise ValueError('Expected a conditional generation model with .model backbone')
    return model.model


def activate_training_checkpoints(model):
    """Enable checkpoint wrappers without enabling dropout in their children."""
    from transformers.modeling_layers import GradientCheckpointingLayer
    model.eval()
    count = 0
    for module in model.modules():
        if isinstance(module, GradientCheckpointingLayer) and module.gradient_checkpointing:
            module.training = True
            count += 1
    if not count:
        raise ValueError('No active decoder checkpoint layers found')
    return count


def load_controller(config, checkpoint=None, *, training=False, merge_lora=False,
                    conv_activation_compat=False):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from .pointer import PointerHead
    if conv_activation_compat:
        if training:
            raise ValueError('Inference kernel configuration is not a training option')
        from blip_live._vendor.runtime.qwen import configure_conv_activation_compat
        configure_conv_activation_compat()
    if not config.get('backbone') or not config.get('revision'):
        raise ValueError('Pin controller backbone and revision')
    if training and merge_lora:
        raise ValueError('Adapter merging is only supported for frozen inference')
    if not torch.cuda.is_available():
        raise RuntimeError('Real controller execution requires CUDA')
    device = torch.device(config.get('device') or f"cuda:{os.environ.get('LOCAL_RANK', '0')}")
    torch.cuda.set_device(device)
    configure_triton_allocator(device)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        config['backbone'], revision=config['revision'], torch_dtype=torch.bfloat16,
        attn_implementation='sdpa', local_files_only=os.environ.get('HF_HUB_OFFLINE') == '1',
        **({'device_map': {'': str(device)}} if merge_lora else {}))
    if checkpoint:
        model = PeftModel.from_pretrained(model, str(checkpoint / 'controller_adapter'), is_trainable=training)
        if merge_lora:
            model = model.merge_and_unload(safe_merge=True)
    elif training:
        matched = [name for name, module in model.named_modules()
                   if isinstance(module, torch.nn.Linear) and 'language_model.' in name
                   and name.rsplit('.', 1)[-1] in LORA_TARGETS]
        if not matched:
            raise ValueError('No language tower LoRA target modules found')
        model = get_peft_model(model, LoraConfig(r=config.get('lora_rank', 64),
            lora_alpha=config.get('lora_alpha', 128), lora_dropout=config.get('lora_dropout', .05),
            bias='none', target_modules=matched, task_type='CAUSAL_LM'))
    else:
        raise ValueError('Evaluation requires a checkpoint')
    model.requires_grad_(False)
    if training:
        for name, parameter in model.named_parameters():
            if 'lora_A' in name or 'lora_B' in name:
                parameter.requires_grad_(True)
        from functools import partial
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={
            'use_reentrant': False, 'context_fn': partial(checkpoint_contexts, device)})
        model.enable_input_require_grads()
    # Eval mode disables dropout for exact rollout/replay parity, while autograd
    # remains enabled during updates. The vision tower is always frozen.
    model.to(device).eval()
    if training:
        activate_training_checkpoints(model)
    processor = AutoProcessor.from_pretrained(config['backbone'], revision=config['revision'])
    runtime = QwenRuntime(model, processor.tokenizer, processor, device,
                          frame_num_tokens=144, generation_prefix_mode='direct')
    runtime.input_alignment = int(config.get('input_alignment', 1))
    if runtime.input_alignment < 1:
        raise ValueError('Positive controller input alignment required')
    head = PointerHead(int(model.config.text_config.hidden_size), config.get('pointer_width', 256)).to(device)
    if checkpoint:
        head.load_state_dict(torch.load(checkpoint / 'pointer_head.pt', map_location='cpu', weights_only=True))
    head.train(training)
    return runtime, head
