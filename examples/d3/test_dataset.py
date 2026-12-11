import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

import dataset


def test_window_padding_statistics_and_camera_order(tmp_path, monkeypatch):
    meta = tmp_path / "meta"
    meta.mkdir()
    features = {key: {"dtype": "float32", "shape": [55]} for key in ("observation.state", "action")}
    features.update({key: {"dtype": "video", "shape": [8, 12, 3]} for key in dataset.IMAGE_KEYS})
    info = {"fps": 40, "codebase_version": "v2.1", "features": features, "chunks_size": 1000,
            "data_path": "{episode_index}.parquet", "video_path": "{video_key}/{episode_index}.mp4"}
    (meta / "info.json").write_text(json.dumps(info))
    (meta / "tasks.jsonl").write_text('{"task": "reach", "task_index": 0}\n{"task": "place", "task_index": 3}')
    (meta / "episodes.jsonl").write_text("\n".join(json.dumps({"episode_index": i, "length": n})
                                                   for i, n in enumerate([42, 3])))
    values = []
    for i, n in enumerate([42, 3]):
        raw = np.arange(n * 55, dtype=np.float32).reshape(n, 55) / 100 + 100 * i
        values.append(raw)
        pq.write_table(pa.table({"action": raw.tolist(), "observation.state": (raw / 2).tolist(),
                                 "frame_index": np.arange(n), "episode_index": np.full(n, i),
                                 "task_index": np.full(n, 3 * i), "timestamp": np.arange(n) / 40}),
                       tmp_path / f"{i}.parquet")

    def decode(path, timestamps, tolerance, backend):
        assert len(timestamps) == 1 and backend == "pyav"
        index = dataset.IMAGE_KEYS.index(path.parent.name)
        return torch.full((1, 3, 8, 12), index + timestamps[0])

    monkeypatch.setattr(dataset, "decode_video_frames", decode)
    ds = dataset.D3Episodes(tmp_path)
    item = ds[2]
    np.testing.assert_allclose(item["action"], values[0][2:42])
    np.testing.assert_allclose(item["observation.state"], values[0][2] / 2)
    assert not item["action_is_pad"].any()
    for i, key in enumerate(dataset.IMAGE_KEYS):
        torch.testing.assert_close(item[key].mean(), torch.tensor(i + 2 / 40))
    end = ds[41]
    assert end["action_is_pad"].tolist() == [False] + [True] * 39
    np.testing.assert_allclose(end["action"], np.tile(values[0][-1], (40, 1)))
    np.testing.assert_allclose(ds[42]["action"][:3], values[1])
    all_actions = np.concatenate(values).astype(np.float64)
    stats = dataset.training_stats([ds])
    np.testing.assert_allclose(stats["action"]["mean"], all_actions.mean(0), rtol=1e-6)
    np.testing.assert_allclose(stats["observation.state"]["std"], all_actions.std(0) / 2, rtol=1e-6)
