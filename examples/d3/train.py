"""Train a shared policy across D3 tasks with the LeRobot ACT implementation used by HUMANO."""
import argparse
import json
import tempfile
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act import ACTConfig, ACTPolicy, make_act_pre_post_processors
from torch.utils.data import ConcatDataset, DataLoader

from dataset import CAMERAS, FPS, HORIZON, IMAGE_KEYS, IMAGE_SIZE, WIDTH, D3Episodes, training_stats


def make_config(device):
    inputs = {"observation.state": PolicyFeature(FeatureType.STATE, (WIDTH,))}
    inputs.update({key: PolicyFeature(FeatureType.VISUAL, (3, *IMAGE_SIZE)) for key in IMAGE_KEYS})
    return ACTConfig(input_features=inputs, output_features={"action": PolicyFeature(FeatureType.ACTION, (WIDTH,))},
                     device=device.type, n_obs_steps=1, chunk_size=HORIZON, n_action_steps=HORIZON,
                     push_to_hub=False)


@torch.inference_mode()
def validation_error(accelerator, policy, preprocess, loader):
    policy.eval()
    total = torch.zeros(2, dtype=torch.float64, device=accelerator.device)
    for batch in loader:
        batch = preprocess(batch)
        pred = policy.predict_action_chunk(batch)
        valid = ~batch["action_is_pad"]
        error = ((pred - batch["action"]).abs() * valid.unsqueeze(-1)).sum((1, 2))
        counts = valid.sum(1) * WIDTH
        total += accelerator.gather_for_metrics(torch.stack((error, counts), dim=1)).sum(0)
    return (total[0] / total[1]).item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--held-out", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=0, help="Intermediate checkpoint interval")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.steps, args.batch_size) < 1 or min(args.workers, args.save_every) < 0:
        parser.error("Expected positive steps and batch size, nonnegative workers and save interval")
    train_paths = [p.resolve() for p in args.train]
    val_paths = [p.resolve() for p in args.held_out]
    if len(set(train_paths)) != len(train_paths) or len(set(val_paths)) != len(val_paths):
        parser.error("A dataset directory was specified twice in the same split")
    if set(train_paths).intersection(val_paths):
        parser.error("Training and held-out episodes must be exported to separate splits")
    accelerator = Accelerator()
    set_seed(args.seed)
    train = [D3Episodes(p) for p in train_paths]
    val = [D3Episodes(p) for p in val_paths]
    if accelerator.is_main_process:
        args.output.mkdir(parents=True, exist_ok=False)
    accelerator.wait_for_everyone()
    cfg = make_config(accelerator.device)
    native = ACTPolicy(cfg)
    preprocess, postprocess = make_act_pre_post_processors(cfg, training_stats(train))
    opt_cfg = cfg.get_optimizer_preset()
    optimizer = opt_cfg.build(native.get_optim_params())
    load = dict(batch_size=args.batch_size, num_workers=args.workers, persistent_workers=args.workers > 0)
    policy, optimizer, loader, held_out = accelerator.prepare(
        native, optimizer, DataLoader(ConcatDataset(train), shuffle=True, **load), DataLoader(ConcatDataset(val), shuffle=False, **load)
    )
    it = iter(loader)
    for step in range(1, args.steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        policy.train()
        loss, _ = policy(preprocess(batch))
        if not torch.isfinite(loss).all():
            raise ValueError(f"Non-finite ACT loss at step {step}")
        accelerator.backward(loss)
        accelerator.clip_grad_norm_(policy.parameters(), opt_cfg.grad_clip_norm)
        optimizer.step()
        optimizer.zero_grad()
        if step == 1 or step % 100 == 0:
            accelerator.print(f"step={step} train_loss={loss.item():.6f}", flush=True)
        if step != args.steps and not (args.save_every and step % args.save_every == 0):
            continue
        mae = validation_error(accelerator, native, preprocess, held_out)
        if not torch.isfinite(torch.tensor(mae)):
            raise ValueError("Non-finite held-out error")
        if accelerator.is_main_process:
            dest = args.output / f"step_{step}"
            with tempfile.TemporaryDirectory(dir=args.output) as tmp:
                checkpoint = Path(tmp) / "checkpoint"
                native.save_pretrained(checkpoint)
                preprocess.save_pretrained(checkpoint)
                postprocess.save_pretrained(checkpoint)
                metadata = {"schema": "d3_act_v2",
                            "training_tasks": sorted({task for ds in train for task in ds.tasks.values()}),
                            "cameras": CAMERAS, "fps": FPS, "step": step, "seed": args.seed,
                            "train_splits": list(map(str, train_paths)), "held_out_splits": list(map(str, val_paths)),
                            "held_out_normalized_mae": mae}
                (checkpoint / "d3.json").write_text(json.dumps(metadata, indent=2) + "\n")
                checkpoint.rename(dest)
            print(f"saved {dest}, held_out_normalized_mae={mae:.6f}", flush=True)
        accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
