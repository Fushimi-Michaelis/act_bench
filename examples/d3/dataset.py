"""Read the per-episode LeRobot v2 exports shared by the D3 policies."""
import json
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from lerobot.datasets.video_utils import decode_video_frames
from lerobot.utils.constants import IMAGENET_STATS
from torchvision.transforms.functional import resize

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
IMAGE_KEYS = tuple(f"observation.images.{cam}" for cam in CAMERAS)
IMAGE_SIZE = (240, 320)
WIDTH = 55
HORIZON = 40
FPS = 40


class D3Episodes(torch.utils.data.Dataset):
    def __init__(self, root):
        self.root = Path(root).resolve()
        meta = self.root / "meta"
        self.info = json.loads((meta / "info.json").read_text())
        if self.info["fps"] != FPS or self.info["codebase_version"] not in {"v2.0", "v2.1"}:
            raise ValueError(f"Expected a 40 Hz LeRobot v2.0/v2.1 split at {self.root}")
        features = self.info["features"]
        for key in ("observation.state", "action"):
            if features[key]["shape"] != [WIDTH] or features[key]["dtype"] != "float32":
                raise ValueError(f"Expected 55 float32 values for {key}")
        for key in IMAGE_KEYS:
            if features[key]["dtype"] != "video" or features[key]["shape"][-1] != 3:
                raise ValueError(f"Expected an RGB video for {key}")
        tasks = [json.loads(line) for line in (meta / "tasks.jsonl").read_text().splitlines()]
        self.tasks = {row["task_index"]: row["task"] for row in tasks}
        if not self.tasks or len(self.tasks) != len(tasks):
            raise ValueError("Expected nonempty task metadata with unique task indices")
        self.episodes = [json.loads(line) for line in (meta / "episodes.jsonl").read_text().splitlines()]
        ids = {ep["episode_index"] for ep in self.episodes}
        if not ids or len(ids) != len(self.episodes) or any(ep["length"] < 1 for ep in self.episodes):
            raise ValueError("Expected nonempty episodes with unique indices")
        self.ends = np.cumsum([ep["length"] for ep in self.episodes]).tolist()

    def path(self, kind, episode, **extra):
        return self.root / self.info[kind + "_path"].format(
            episode_chunk=episode // self.info["chunks_size"], episode_index=episode, **extra
        )

    @lru_cache(maxsize=4)
    def numeric(self, slot):
        ep = self.episodes[slot]
        episode = ep["episode_index"]
        table = pq.read_table(self.path("data", episode), columns=[
            "observation.state", "action", "timestamp", "frame_index", "episode_index", "task_index"
        ])
        n = ep["length"]
        times = table["timestamp"].to_numpy()
        if (len(table) != n or not np.array_equal(table["frame_index"].to_numpy(), np.arange(n))
                or not np.all(table["episode_index"].to_numpy() == episode)
                or not np.isin(table["task_index"].to_numpy(), list(self.tasks)).all()
                or not np.allclose(times, np.arange(n) / FPS, atol=1e-4, rtol=0)):
            raise ValueError(f"Invalid frame, task, or 40 Hz timestamp sequence in episode {episode}")
        arrays = {}
        for key in ("observation.state", "action"):
            values = np.array(table[key].to_pylist(), dtype=np.float32)
            if values.shape != (n, WIDTH) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {key} in episode {episode}")
            arrays[key] = values
        return arrays, times

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        slot = bisect_right(self.ends, index)
        frame = index - (self.ends[slot - 1] if slot else 0)
        arrays, times = self.numeric(slot)
        offsets = frame + np.arange(HORIZON)
        n = len(times)
        sample = {"observation.state": torch.from_numpy(arrays["observation.state"][frame]),
                  "action": torch.from_numpy(arrays["action"][offsets.clip(max=n - 1)]),
                  "action_is_pad": torch.from_numpy(offsets >= n)}
        for key in IMAGE_KEYS:
            path = self.path("video", self.episodes[slot]["episode_index"], video_key=key)
            image = decode_video_frames(path, [float(times[frame])], 0.5 / FPS, backend="pyav")[0]
            sample[key] = resize(image, list(IMAGE_SIZE), antialias=True)
        return sample


def training_stats(splits):
    """Frame-weighted statistics over all training episodes from every input split."""
    means, sums = {}, {}
    count = 0
    for split in splits:
        for slot in range(len(split.episodes)):
            arrays, times = split.numeric(slot)
            n = len(times)
            for key, values in arrays.items():
                values = values.astype(np.float64)
                mean = values.mean(axis=0)
                delta = mean - means.get(key, mean)
                sums[key] = (sums.get(key, 0) + ((values - mean) ** 2).sum(axis=0)
                             + delta**2 * count * n / (count + n))
                means[key] = mean - delta * count / (count + n)
            count += n
    stats = {key: {"mean": torch.tensor(mean, dtype=torch.float32),
                   "std": torch.tensor(np.sqrt(sums[key] / count), dtype=torch.float32)}
             for key, mean in means.items()}
    for key in IMAGE_KEYS:
        stats[key] = {name: torch.tensor(value) for name, value in IMAGENET_STATS.items()}
    return stats
