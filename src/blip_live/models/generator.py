"""Frozen local Qwen answer generation at controller-selected Response frames."""
from __future__ import annotations

import torch

from blip_live._vendor.runtime.qwen import QwenRuntime
from blip_live._vendor.runtime.qwen_adapters import remove_empty_think_generation_suffix
from blip_live.models.pointer import decision_messages, option_text


def forced_response(runtime, messages, vision, max_new_tokens=96):
    inputs = remove_empty_think_generation_suffix(runtime.assemble_turn(messages, vision), runtime.tokenizer)
    inputs = {k: v.to(runtime.device) if hasattr(v, 'to') else v for k, v in inputs.items()}
    prefix = runtime.tokenizer('</Response>', add_special_tokens=False, return_tensors='pt')['input_ids'].to(runtime.device)
    for name, fill in (('input_ids', prefix), ('attention_mask', torch.ones_like(prefix)),
                       ('mm_token_type_ids', torch.zeros_like(prefix))):
        if name in inputs:
            inputs[name] = torch.cat([inputs[name], fill], dim=1)
    with torch.inference_mode(), runtime._cached_image_features(vision):
        output = runtime.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    answer = runtime.processor.batch_decode(output[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)[0].strip()
    if not answer:
        raise RuntimeError('Answer generator returned empty text')
    return answer


class FrozenGenerator:
    def __init__(self, config, *, fast_eval=False, optimized=False, merge_lora=False,
                 conv_activation_compat=False):
        if not config.get('checkpoint') or not config.get('backbone') or not config.get('revision'):
            raise ValueError('Configure a frozen generator checkpoint, backbone, and revision')
        if config.get('device'):
            # Runtime loader uses LOCAL_RANK; move after loading only for the explicit device.
            import os
            old = os.environ.get('LOCAL_RANK')
            os.environ['LOCAL_RANK'] = str(torch.device(config['device']).index)
            try:
                self.runtime = QwenRuntime.load(checkpoint=config['checkpoint'], model_name=config['backbone'],
                                                model_revision=config['revision'], direct_gpu_load=fast_eval,
                                                merge_lora=merge_lora,
                                                conv_activation_compat=conv_activation_compat)
            finally:
                if old is None:
                    os.environ.pop('LOCAL_RANK', None)
                else:
                    os.environ['LOCAL_RANK'] = old
        else:
            self.runtime = QwenRuntime.load(checkpoint=config['checkpoint'], model_name=config['backbone'],
                                            model_revision=config['revision'], direct_gpu_load=fast_eval,
                                            merge_lora=merge_lora,
                                            conv_activation_compat=conv_activation_compat)
        from blip_live.data.frames import EpisodeFrames
        self.frames = EpisodeFrames(self.runtime, cache_frames=128, persistent_decoder=fast_eval)
        self.max_new_tokens = config.get('max_new_tokens', 96)
        self.image_source = None
        self.optimized = optimized
        self.runtime.cached_vision_inputs = optimized

    def __call__(self, row):
        from blip_live.streaming import physical_row
        physical = physical_row(row)
        prefetched = ({key: pair[0] for key, pair in self.image_source.frames.items()}
                      if self.image_source is not None else None)
        _, vision, _, _ = self.frames.prepare(row, prefetched=prefetched,
                                            build_inputs=not self.optimized)
        images = [self.frames.frames[(row['video_path'], t['frame_index'])][0] for t in physical['turns']]
        messages = decision_messages(physical, images)
        last = messages[-1]['content'][-1]
        if last['type'] != 'text' or last['text'] != option_text():
            raise ValueError('Generator handoff lost option marker')
        messages[-1]['content'].pop()
        return forced_response(self.runtime, messages, vision, self.max_new_tokens)
