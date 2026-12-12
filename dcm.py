"""Command-line interface for the EfficientNetV2-DCM model in model.py."""

import argparse
import copy
import csv
import inspect
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

import model as dcm


PARTS = ("train", "val", "test")


def group_split(groups, manifest=None):
    """Keep every acquisition folder intact. Accept the original assignments if supplied."""
    keys = sorted(set(groups))
    if len(keys) < 3:
        raise ValueError("Need at least three acquisition folders for train, val and test.")
    if manifest is None:
        random.Random(dcm.SEED).shuffle(keys)
        n = max(1, round(len(keys) / 10))
        labels = ["train"] * (len(keys) - 2 * n) + ["val"] * n + ["test"] * n
        return dict(zip(keys, labels))

    assignments = {}
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row.get("group")
            if not key or key in assignments or row.get("split") not in PARTS:
                raise ValueError(f"Invalid or duplicate group in {manifest}: {row}")
            assignments[key] = row["split"]
    if set(assignments) != set(keys) or set(assignments.values()) != set(PARTS):
        raise ValueError("The split CSV must cover every folder once and include train, val and test.")
    return assignments


def dataset_parts(root, manifest=None, verify=False):
    if verify:
        for image in root.glob("*/*/*"):
            if image.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"} and not re.search(r"\d", image.stem):
                raise ValueError(f"Missing concentration in filename: {image}")
    dataset = dcm.CoalDustDataset(root, transform=dcm.val_transform)
    groups = []
    for path, target, wind in dataset.samples:
        rel = Path(path).relative_to(root)
        # Prevent the permissive legacy parser from silently substituting zero wind
        # or reading a timestamp as the concentration.
        if not re.fullmatch(r"(?:wind_)?\d+(?:[.,，]\d+)?", rel.parts[0]):
            raise ValueError(f"Expected a wind folder such as 0.23 or wind_0.23: {rel}")
        if not re.search(r"_\d+(?:[.,，]\d+)?$", rel.stem):
            raise ValueError(f"Expected a filename ending in _<concentration>: {rel}")
        if not math.isfinite(wind) or not math.isfinite(target):
            raise ValueError(f"Non-finite measurement: {rel}")
        groups.append(rel.parent.as_posix())
        if verify:
            with Image.open(path) as image:
                image.convert("RGB")

    assignment = group_split(groups, manifest)
    indices = {part: [] for part in PARTS}
    for i, group in enumerate(groups):
        indices[assignment[group]].append(i)
    counts = Counter(assignment.values())
    for part in PARTS:
        print(f"{part}: groups={counts[part]}, images={len(indices[part])}")
    if verify:
        print("Images per group (size: count):", dict(sorted(Counter(Counter(groups).values()).items())))
    print(f"First sample: {dataset.samples[0][0]} | {dataset.samples[0][1]} mg/m³ | "
          f"{dataset.samples[0][2]} m/s")
    return dataset, assignment, indices


def loader(dataset, indices, args, train=False):
    subset = Subset(copy.copy(dataset), indices)
    if train:
        subset.dataset.transform = dcm.train_transform
    return DataLoader(subset, batch_size=args.batch_size, shuffle=train,
                      num_workers=args.workers, pin_memory=args.device.type == "cuda")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def train(args):
    data, assignments, indices = dataset_parts(args.data, args.split)
    train_loader = loader(data, indices["train"], args, train=True)
    val_loader = loader(data, indices["val"], args)
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError(f"Choose a new or empty run directory: {args.out}")
    net = dcm.CoalDustModel(pretrained=not args.no_pretrained, mode="vector",
                            num_film_layers=args.film_layers).to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=dcm.LR, weight_decay=dcm.WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "split.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "split"])
        writer.writerows(sorted(assignments.items()))
    best = math.inf
    history = []
    for epoch in range(1, args.epochs + 1):
        loss, mae = dcm.train_one_epoch(net, train_loader, opt, args.device)
        val_loss, val_mae = dcm.validate(net, val_loader, args.device)[:2]
        schedule.step(val_loss)
        history.append(dict(epoch=epoch, train_loss=loss, train_mae=mae,
                            val_loss=val_loss, val_mae=val_mae))
        write_json(args.out / "history.json", history)
        print(f"Epoch {epoch}/{args.epochs} | train MAE {mae:.4f} | val MAE {val_mae:.4f}")
        if val_mae < best:
            best = val_mae
            torch.save({"epoch": epoch, "model_state_dict": net.state_dict(), "groups": assignments,
                        "val_mae": best, "film_layers": args.film_layers},
                       args.out / "best_model.pth")
    print(f"Best validation MAE {best:.4f} mg/m³ | {args.out / 'best_model.pth'}")


def load_model(checkpoint, device, groups=None):
    # torch 1.11 predates weights_only. Only load checkpoints from trusted sources.
    options = {"weights_only": True} if "weights_only" in inspect.signature(torch.load).parameters else {}
    saved = torch.load(checkpoint, map_location="cpu", **options)
    if groups is not None and "groups" in saved and saved["groups"] != groups:
        raise ValueError("Group assignments differ from training. Use this run's original split.csv.")
    state = saved["model_state_dict"]
    # Legacy model.py checkpoints carry the architecture in their state keys.
    mode = "feature" if any(k.startswith("film_feature.") for k in state) else "vector"
    depth = len({k.split(".")[2] for k in state if k.startswith("film_stack.blocks.")})
    net = dcm.CoalDustModel(pretrained=False, mode=mode, num_film_layers=depth)
    net.load_state_dict(state)
    return net.to(device).eval()


@torch.no_grad()
def predict(args):
    if not math.isfinite(args.wind) or args.wind < 0:
        raise ValueError("--wind must be a finite, non-negative speed in m/s.")
    with Image.open(args.image) as image:
        x = dcm.val_transform(image.convert("RGB")).unsqueeze(0).to(args.device)
    net = load_model(args.checkpoint, args.device)
    mu, logvar, _, _ = net(x, torch.tensor([args.wind], device=args.device))
    print(json.dumps({"mean_mg_m3": mu.item(), "std_mg_m3": (0.5 * logvar).exp().item()},
                     allow_nan=False))


@torch.no_grad()
def evaluate(args):
    split = args.split or args.checkpoint.with_name("split.csv")
    dataset, assignments, indices = dataset_parts(args.data, split)
    test = loader(dataset, indices["test"], args)
    net = load_model(args.checkpoint, args.device, assignments)
    means, stds = [], []
    for images, _, winds in test:
        mu, logvar, _, _ = net(images.to(args.device), winds.to(args.device))
        means.extend(mu.cpu().tolist())
        stds.extend((0.5 * logvar).exp().cpu().tolist())
    samples = [dataset.samples[i] for i in indices["test"]]
    targets = [sample[1] for sample in samples]
    mae, rmse, r2, mape = dcm.evaluate_metrics(means, targets)
    metrics = dict(n=len(targets), mae_mg_m3=mae, rmse_mg_m3=rmse,
                   r2=r2 if len(set(targets)) > 1 else None,
                   mape_pct=mape if math.isfinite(mape) else None)
    out = args.out or args.checkpoint.parent / "test"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "metrics.json", metrics)
    with (out / "evaluation_results_uncertainty.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # The first eight columns match the positional input of Fig.8.Scatter plot.py.
        writer.writerow(["true", "pred_mean", "pred_std", "upper_1sigma", "lower_1sigma",
                         "upper_95", "lower_95", "wind_m_s", "image"])
        for (path, y, wind), mu, sd in zip(samples, means, stds):
            writer.writerow([y, mu, sd, mu + sd, mu - sd, mu + 1.96 * sd, mu - 1.96 * sd,
                             wind, Path(path).relative_to(args.data).as_posix()])
    print(json.dumps(metrics, indent=2))


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="Decode images and preview the group split.")
    fit = commands.add_parser("train", help="Train with vector-level FiLM.")
    test = commands.add_parser("evaluate", help="Evaluate the held-out test groups.")
    infer = commands.add_parser("predict", help="Estimate concentration for one image.")
    for cmd in (check, fit, test):
        cmd.add_argument("--data", type=Path, required=True, help="Parent of the wind folders.")
        cmd.add_argument("--split", type=Path, help="CSV with group,split columns.")
    for cmd in (test, infer):
        cmd.add_argument("--checkpoint", type=Path, required=True)
    for cmd in (fit, test, infer):
        cmd.add_argument("--device", choices=["cpu", "cuda"], default=dcm.DEVICE.type)
    for cmd in (fit, test):
        cmd.add_argument("--batch-size", type=positive_int, default=dcm.BATCH_SIZE)
        cmd.add_argument("--workers", type=int, default=0)
    fit.add_argument("--out", type=Path, default=Path("runs/dcm"))
    fit.add_argument("--epochs", type=positive_int, default=100)
    fit.add_argument("--film-layers", type=positive_int, default=3)
    fit.add_argument("--no-pretrained", action="store_true", help="Skip the backbone download.")
    test.add_argument("--out", type=Path, help="Defaults to test/ beside the checkpoint.")
    infer.add_argument("--image", type=Path, required=True)
    infer.add_argument("--wind", type=float, required=True, help="Wind speed in m/s.")
    args = parser.parse_args()
    if getattr(args, "workers", 0) < 0:
        parser.error("--workers must be non-negative.")
    if args.command != "check":
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA unavailable. Use --device cpu or check the PyTorch installation.")
        if not dcm.TIMM_AVAILABLE:
            parser.error("Install the timm dependency in requirements.txt.")
        args.device = torch.device(args.device)
    try:
        if args.command == "check":
            dataset_parts(args.data, args.split, verify=True)
        else:
            {"train": train, "evaluate": evaluate, "predict": predict}[args.command](args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
