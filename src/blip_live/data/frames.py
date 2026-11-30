from __future__ import annotations

import time
from collections import OrderedDict
import torch
from blip_live.data.video import decode_indices, SequentialVideoCache
from blip_live.models.pointer import decision_inputs, decision_messages


class EpisodeFrames:
    def __init__(self, runtime, *, cache_frames: int = 0,
                 defer_vision: bool = False, persistent_decoder: bool = False):
        self.runtime = runtime
        if cache_frames < 0:
            raise ValueError("cache_frames must be nonnegative")
        self.cache_frames = cache_frames
        self.defer_vision = defer_vision
        self.episode_id = None
        self.frames = OrderedDict()
        self.frame_requests = 0
        self.frame_cache_hits = 0
        self.decoder = SequentialVideoCache(maximum=1) if persistent_decoder else None

    def prepare_episode_cpu(self, spec):
        """CPU-only preparation, safe to overlap with the current GPU rollout."""
        images = self.runtime._resize(decode_indices(spec['video_path'], spec['source_indices']))
        return images, [self.runtime.encode_frame(image) for image in images]

    def prefetch_episode(self, spec, prepared=None):
        """Cache independent frame features; language inputs remain causal windows."""
        path = spec['video_path']
        indices = spec['source_indices']
        self.frames.clear()
        self.cache_frames = max(self.cache_frames, len(indices))
        if prepared is None:
            decode = self.decoder.decode if self.decoder is not None else decode_indices
            images = self.runtime._resize(decode(path, indices))
            vision = [self.runtime.encode_frame(image) for image in images]
        else:
            images, vision = prepared
        self.runtime.encode_frames_features(vision)
        self.frames.update(((path, index), pair)
                           for index, pair in zip(indices, zip(images, vision, strict=True), strict=True))

    def close(self):
        if self.decoder is not None:
            self.decoder.close()

    def prepare(self, row: dict, timings: dict[str, float] | None = None,
                prefetched: dict | None = None, *, cpu_only: bool = False,
                build_inputs: bool = True):
        def mark(name: str, start: float):
            if timings is not None:
                torch.cuda.synchronize(self.runtime.device)
                timings[name] = timings.get(name, 0.0) + time.perf_counter() - start

        if not self.cache_frames and row["episode_id"] != self.episode_id:
            self.episode_id = row["episode_id"]
            self.frames = OrderedDict()
        from blip_live.streaming import physical_row
        row = physical_row(row)
        indices = [int(turn["frame_index"]) for turn in row["turns"]]
        keys = [(row["video_path"], index) if self.cache_frames else index for index in indices]
        missing = [index for index, key in zip(indices, keys) if key not in self.frames]
        self.frame_requests += len(indices)
        self.frame_cache_hits += len(indices) - len(missing)
        if missing:
            start = time.perf_counter()
            path = row["video_path"]
            if prefetched is not None and all((path, index) in prefetched for index in missing):
                images = [prefetched[path, index] for index in missing]
            else:
                decode = self.decoder.decode if self.decoder is not None else decode_indices
                images = self.runtime._resize(decode(path, missing))
            mark("decode_resize", start)
            start = time.perf_counter()
            frames = [self.runtime.encode_frame(image) for image in images]
            mark("image_prepare", start)
            start = time.perf_counter()
            if not self.defer_vision and not cpu_only:
                self.runtime.encode_frames_features(frames)
            mark("vision_encode", start)
            for index, pair in zip(missing, zip(images, frames, strict=True), strict=True):
                key = (row["video_path"], index) if self.cache_frames else index
                self.frames[key] = pair
        start = time.perf_counter()
        images = [self.frames[key][0] for key in keys]
        vision = [self.frames[key][1] for key in keys]
        if self.cache_frames:
            for key in keys:
                self.frames.move_to_end(key)
            while len(self.frames) > self.cache_frames:
                self.frames.popitem(last=False)
        if not build_inputs:
            return None, vision, None, None
        messages = decision_messages(row, images)
        inputs, options, decision = decision_inputs(
            self.runtime, messages, vision, device="cpu" if cpu_only else None)
        if int((inputs["input_ids"] == self.runtime.processor.image_token_id).sum()) != 144 * len(indices):
            raise ValueError("visual slot admission failure")
        mark("input_assembly", start)
        return inputs, vision, options, decision

