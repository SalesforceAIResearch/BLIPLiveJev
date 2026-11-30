from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Iterator
import torch
from .config import QWEN_MODEL_NAME, QWEN_MODEL_REVISION
from .qwen_adapters import apply_adapter_scale, remove_empty_think_generation_suffix


def configure_conv_activation_compat():
    """Use CUDA convolution while retaining the original BF16 activation rounding."""
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
    from transformers.models.qwen3_5 import modeling_qwen3_5
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe

    def activate(value, activation):
        if activation is None:
            return value
        if activation not in ('silu', 'swish'):
            raise ValueError(f'Unsupported causal convolution activation: {activation}')
        return torch.nn.functional.silu(value)

    def convolution(x, weight, bias=None, activation=None, **kwargs):
        return activate(causal_conv1d_fn(x, weight, bias, activation=None, **kwargs), activation)

    def update(x, conv_state, weight, bias=None, activation=None, **kwargs):
        return activate(causal_conv1d_update(x, conv_state, weight, bias,
                                            activation=None, **kwargs), activation)

    for module in (modeling_qwen3_5, modeling_qwen3_5_moe):
        module.causal_conv1d_fn, module.causal_conv1d_update = convolution, update


@dataclass
class FrameVision:
    """Image-processor output for a single frame.

    ``image_embeds`` is the vision-tower output for this frame, filled once by
    ``encode_frames_features`` so later turns can skip re-running the tower on
    the sliding 32-frame window.
    """

    pixel_values: torch.Tensor
    grid: torch.Tensor
    num_tokens: int
    image_embeds: torch.Tensor | None = None



@dataclass
class QwenRuntime:
    model: object
    tokenizer: object
    processor: object
    device: torch.device
    frame_fps: int = 1
    frame_resolution: int = 384
    frame_num_tokens: int = 144
    # "direct" matches how every Qwen v24 adapter was trained. "native" keeps
    # Qwen's empty-think suffix, which biases the first generated token toward
    # </Response>; see qwen_last_response_antirepeat.md section 1.2.
    generation_prefix_mode: str = "direct"
    adapter_scale: float = 1.0
    cached_vision_inputs: bool = False
    single_pass_inputs: bool = False

    @classmethod
    def load(
        cls,
        *,
        checkpoint: str | None = None,
        model_name: str = QWEN_MODEL_NAME,
        model_revision: str = QWEN_MODEL_REVISION,
        frame_fps: int = 1,
        frame_num_tokens: int = 144,
        adapter_scale: float = 1.0,
        generation_prefix_mode: str = "direct",
        direct_gpu_load: bool = False,
        merge_lora: bool = False,
        conv_activation_compat: bool = False,
    ) -> QwenRuntime:
        if int(frame_fps) != 1:
            raise ValueError("benchmark generation is pinned to a 1 FPS target")
        if generation_prefix_mode not in {"native", "direct"}:
            raise ValueError(f"unknown generation_prefix_mode: {generation_prefix_mode!r}")
        from peft import PeftModel
        from transformers import AutoProcessor, Qwen3_5MoeForConditionalGeneration
        if conv_activation_compat:
            configure_conv_activation_compat()

        if torch.cuda.is_available():
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")

        local_files_only = os.environ.get("HF_HUB_OFFLINE") == "1"
        model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
            model_name,
            revision=model_revision,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            experts_implementation="grouped_mm",
            local_files_only=local_files_only,
            **({'device_map': {'': str(device)}} if direct_gpu_load else {}),
        )
        text_cfg = getattr(model.config, "text_config", None)
        if text_cfg is not None:
            text_cfg._experts_implementation = "grouped_mm"
        model.config._experts_implementation = "grouped_mm"
        if checkpoint:
            model = PeftModel.from_pretrained(model, checkpoint, is_trainable=False)
            n_scaled = apply_adapter_scale(model, adapter_scale)
            if merge_lora:
                model = model.merge_and_unload(safe_merge=True)
            print(
                f"[qwen-stream] adapter={checkpoint} adapter_scale={adapter_scale} "
                f"lora_layers={n_scaled}",
                flush=True,
            )
        elif adapter_scale != 1.0:
            raise ValueError("adapter_scale other than 1.0 requires a checkpoint")
        model.requires_grad_(False)
        if not direct_gpu_load:
            model.to(device)
        elif any(parameter.device != device for parameter in model.parameters()):
            raise RuntimeError('Direct GPU loading left a model parameter on another device')
        model.eval()
        processor = AutoProcessor.from_pretrained(
            model_name,
            revision=model_revision,
            local_files_only=local_files_only,
        )
        return cls(
            model,
            processor.tokenizer,
            processor,
            device,
            int(frame_fps),
            frame_num_tokens=frame_num_tokens,
            generation_prefix_mode=generation_prefix_mode,
            adapter_scale=float(adapter_scale),
        )

    def _resize(self, images: list[Image.Image]) -> list[Image.Image]:
        from PIL import Image
        target = (self.frame_resolution, self.frame_resolution)
        resampling = getattr(Image, "Resampling", Image).BICUBIC
        return [
            image if image.size == target else image.resize(target, resampling) for image in images
        ]

    def encode_frame(self, image: Image.Image) -> FrameVision:
        """Preprocess one frame, for callers that cache across turns."""
        image_processor = self.processor.image_processor
        processed = image_processor(images=[image], return_tensors="pt")
        grid = torch.as_tensor(processed["image_grid_thw"])
        if tuple(grid.shape) != (1, 3):
            raise ValueError(f"expected one image grid, got shape {tuple(grid.shape)}")
        merge = int(image_processor.merge_size)
        num_tokens = int(grid.prod().item()) // (merge * merge)
        if num_tokens != self.frame_num_tokens:
            raise ValueError(
                f"frame produced {num_tokens} image tokens, expected {self.frame_num_tokens}"
            )
        return FrameVision(torch.as_tensor(processed["pixel_values"]), grid, num_tokens)

    def _conditional_model(self):
        """Unwrap Peft to the Qwen ForConditionalGeneration that owns vision."""
        model = self.model
        if model is None:
            return None
        getter = getattr(model, "get_base_model", None)
        if callable(getter):
            model = getter()
        return model

    @torch.no_grad()
    def encode_frames_features(
        self, frames: list[FrameVision], *, chunk: int = 8
    ) -> None:
        """Run the vision tower once per frame and stash ``image_embeds``.

        Turns still prefill the 32-frame *language* window, but they reuse these
        embeddings instead of encoding the same pixels up to 32 times.
        """
        core = self._conditional_model()
        if core is None or not hasattr(core, "get_image_features"):
            return
        missing = [frame for frame in frames if frame.image_embeds is None]
        if not missing:
            return
        inner = getattr(core, "model", core)
        visual = getattr(inner, "visual", None)
        dtype = getattr(visual, "dtype", torch.bfloat16)
        if chunk < 1:
            raise ValueError(f"feature chunk must be >= 1, got {chunk}")
        for start in range(0, len(missing), chunk):
            batch = missing[start : start + chunk]
            pixels = torch.cat([frame.pixel_values for frame in batch], dim=0).to(
                device=self.device, dtype=dtype
            )
            grid = torch.cat(
                [frame.grid.to(device=self.device) for frame in batch], dim=0
            )
            output = core.get_image_features(pixels, grid, return_dict=True)
            parts = output.pooler_output
            if torch.is_tensor(parts):
                parts = torch.split(parts, [frame.num_tokens for frame in batch])
            if len(parts) != len(batch):
                raise ValueError(
                    f"vision tower returned {len(parts)} feature groups "
                    f"for {len(batch)} frames"
                )
            for frame, embeds in zip(batch, parts):
                if int(embeds.shape[0]) != frame.num_tokens:
                    raise ValueError(
                        f"frame features {tuple(embeds.shape)} != "
                        f"{frame.num_tokens} image tokens"
                    )
                frame.image_embeds = embeds.detach()

    @contextmanager
    def _cached_image_features(
        self, vision: list[FrameVision]
    ) -> Iterator[None]:
        """Feed stashed tower outputs into generate without re-running visual."""
        core = self._conditional_model()
        inner = getattr(core, "model", None) if core is not None else None
        if (
            inner is None
            or not vision
            or any(frame.image_embeds is None for frame in vision)
        ):
            yield
            return
        cat = torch.cat([frame.image_embeds for frame in vision], dim=0)
        split_sizes = [frame.num_tokens for frame in vision]
        original = inner.get_image_features

        def cached_get_image_features(pixel_values, image_grid_thw=None, **kwargs):
            del pixel_values, image_grid_thw, kwargs
            return SimpleNamespace(pooler_output=torch.split(cat, split_sizes))

        inner.get_image_features = cached_get_image_features
        try:
            yield
        finally:
            inner.get_image_features = original

    def assemble_turn(self, messages: list[dict], vision: list[FrameVision]) -> dict:
        """Rebuild the processor's ``tokenize=True`` output from cached frames.

        Mirrors what Qwen3VLProcessor does internally: render the template with
        one placeholder per image, expand each placeholder to that frame's token
        count, then attach the already-preprocessed patches.
        """
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        image_token = self.processor.image_token
        parts = text.split(image_token)
        if len(parts) - 1 != len(vision):
            raise ValueError(
                f"template emitted {len(parts) - 1} image placeholders "
                f"for {len(vision)} cached frames"
            )
        rendered = [parts[0]]
        for frame, tail in zip(vision, parts[1:]):
            rendered.append(image_token * frame.num_tokens)
            rendered.append(tail)
        encoded = self.tokenizer(
            "".join(rendered),
            add_special_tokens=False,
            return_tensors="pt",
        )
        return self.inputs_from_tokens(encoded, vision)

    def inputs_from_tokens(self, encoded: dict, vision: list[FrameVision]) -> dict:
        """Attach visual inputs to already-tokenized text without tokenizing again."""
        input_ids = encoded["input_ids"]
        if self.cached_vision_inputs:
            if not vision or any(frame.image_embeds is None for frame in vision):
                raise RuntimeError('Lightweight inputs require all causal cached vision features')
            # The guarded feature cache supplies the real embeddings. A nonempty
            # sentinel enters Qwen's image-scatter path without copying raw patches.
            pixels = vision[0].pixel_values[:1]
        else:
            pixels = torch.cat([frame.pixel_values for frame in vision], dim=0)
        return {
            "input_ids": input_ids,
            "attention_mask": encoded["attention_mask"],
            "mm_token_type_ids": (input_ids == self.processor.image_token_id).to(input_ids.dtype),
            "pixel_values": pixels,
            "image_grid_thw": torch.cat([frame.grid for frame in vision], dim=0),
        }

    @torch.no_grad()
    def generate_turn(
        self,
        messages: list[dict],
        *,
        max_new_tokens: int,
        vision: list[FrameVision] | None = None,
    ) -> str:
        if vision is None:
            inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=False,
            )
        else:
            inputs = self.assemble_turn(messages, vision)
        if self.generation_prefix_mode == "direct":
            inputs = remove_empty_think_generation_suffix(inputs, self.tokenizer)
        inputs = {
            key: value.to(self.device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }
        cached = vision if vision is not None else []
        with self._cached_image_features(cached):
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        input_len = int(inputs["input_ids"].shape[1])
        return self.processor.batch_decode(
            output[:, input_len:],
            skip_special_tokens=True,
        )[0].strip()

