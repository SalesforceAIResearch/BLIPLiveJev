from __future__ import annotations

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from blip_live.evaluation.runner import rollout


def episode(frames: int = 3) -> dict:
    return {
        "span_id": "example",
        "video_id": "video",
        "video_path": "unused.mp4",
        "question": "What happens?",
        "source_indices": list(range(frames)),
        "timestamps": [float(i) for i in range(frames)],
        "gold_answers": [],
        "data_source": "web",
        "split": "evaluation",
        "decode_start": 0,
        "rollout_start": 0,
        "rollout_stop": frames,
        "rollout_frames": frames,
        "prefix_turns": [],
        "initial_memory": None,
    }


@unittest.skipIf(torch is None, "PyTorch inference dependencies are not installed")
class InferenceContractTest(unittest.TestCase):
    def test_rollout_uses_raw_argmax(self):
        scores = [torch.tensor([3.0, 2.0, 1.0]), torch.tensor([1.0, 4.0, 2.0])]

        def policy(_row):
            return scores.pop(0)

        trace = rollout(episode(2), policy, lambda _row: "unused")
        self.assertEqual([step["action"] for step in trace["steps"]], [0, 1])
        self.assertEqual(trace["model_response_list"], [])

    def test_generator_runs_only_on_response(self):
        calls = []

        def generator(row):
            calls.append(row["frame_index"])
            return "A person enters the room."

        trace = rollout(
            episode(2),
            lambda row: torch.tensor([0.0, 0.0, 1.0 if row["frame_index"] == 1 else -1.0]),
            generator,
        )
        self.assertEqual(calls, [1])
        self.assertEqual(trace["model_response_list"][0]["time"], 1.0)


if __name__ == "__main__":
    unittest.main()
