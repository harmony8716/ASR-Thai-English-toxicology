"""Shared two-GPU training, validation, and checkpoint selection."""

import argparse
import json
import math
import os
import random
import time
import unicodedata
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from pythainlp.tokenize import word_tokenize
from rapidfuzz.distance import Levenshtein
from torch.nn.parallel import DistributedDataParallel

from dataset import load_dataset


@dataclass(frozen=True)
class Recipe:
    model: str
    family: str
    per_gpu: int
    accumulation: int
    lr: float
    epochs: int
    decode_batch: int
    loss_batch: int

    @property
    def effective_batch(self):
        return 2 * self.per_gpu * self.accumulation


def score(reference, prediction):
    ref, hyp = (unicodedata.normalize("NFC", text) for text in (reference, prediction))
    chars = ["".join(text.split()) for text in (ref, hyp)]
    words = [[w for w in word_tokenize(text, engine="newmm", keep_whitespace=False) if not w.isspace()]
             for text in (ref, hyp)]
    return (Levenshtein.distance(*chars), len(chars[0]), Levenshtein.distance(*words), len(words[0]))


def lr_factor(step, warmup, total):
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.1 + 0.45 * (1 + math.cos(math.pi * progress))


def epoch_batches(count, recipe, rank, epoch):
    batch = recipe.effective_batch
    indices = torch.randperm(count, generator=torch.Generator().manual_seed(42 + epoch))
    updates = indices[:count // batch * batch].reshape(-1, 2, recipe.accumulation, recipe.per_gpu)
    return updates[:, rank].tolist()


def log(output, name, record):
    with (output / name).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")


@torch.no_grad()
def evaluate(adapter, dataset, recipe, rank, device):
    adapter.eval()
    for module in adapter.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm) and module.track_running_stats:
            for buffer in (module.running_mean, module.running_var, module.num_batches_tracked):
                dist.broadcast(buffer, src=0)
    # Score each validation segment on exactly one GPU.
    assigned = range(rank, len(dataset), 2)
    totals = np.zeros(6, dtype=np.float64)
    for start in range(0, len(assigned), recipe.decode_batch):
        rows = [dataset[i] for i in assigned[start:start + recipe.decode_batch]]
        adapter.eval()
        # BF16 applies to both loss and transcription.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for offset in range(0, len(rows), recipe.loss_batch):
                group = rows[offset:offset + recipe.loss_batch]
                totals[4] += float(adapter(group, device)) * len(group)
            predictions = adapter.decode(rows, device)
        for row, prediction in zip(rows, predictions, strict=True):
            totals[:4] += score(row["text"], prediction)
        totals[5] += len(rows)
    counts = torch.tensor(totals, device=device)
    dist.all_reduce(counts)
    ce, chars, we, words, loss, segments = counts.tolist()
    if segments != len(dataset) or not chars or not words or not math.isfinite(loss):
        raise ValueError("Incomplete validation or invalid loss")
    adapter.train().requires_grad_(True)
    return dict(cer_percent=100 * ce / chars, wer_percent=100 * we / words, validation_loss=loss / segments)


def fit(args, recipe, adapter_class, rank, device):
    random.seed(42 + rank)
    np.random.seed(42 + rank)
    torch.manual_seed(42 + rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    train, valid = load_dataset(args.data)
    steps = len(train) // recipe.effective_batch
    if steps < 1:
        raise ValueError("Training split is smaller than one effective batch")
    total = steps * recipe.epochs
    warmup, interval = math.ceil(total * 0.05), math.ceil(steps / 4)
    model_path = args.models / recipe.model.split("/")[-1]
    adapter = adapter_class(model_path, recipe.family).to(device)
    is_nemo = recipe.family.startswith("nemo_")
    # Keep waveforms on CPU until the family processor builds device inputs.
    model = DistributedDataParallel(adapter, device_ids=None, broadcast_buffers=False, find_unused_parameters=is_nemo)
    decay, no_decay = [], []
    for name, param in adapter.named_parameters():
        group = no_decay if param.ndim < 2 or name.endswith(".bias") or "norm" in name.lower() else decay
        group.append(param)
    weight_decay = 0.001 if is_nemo else 0.01
    betas = (0.9, 0.98 if is_nemo else 0.999)
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=recipe.lr, betas=betas, eps=1e-8)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(step, warmup, total))
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        settings = dict(**asdict(recipe), effective_batch=recipe.effective_batch, gpus=2, seed=42, betas=betas,
                        weight_decay=weight_decay, precision="bf16", optimizer="AdamW", lr_schedule="warmup_cosine",
                        warmup_steps=warmup, minimum_lr_ratio=0.1, grad_clip=1.0, eval_steps=interval,
                        patience=4, minimum_epochs=1, steps_per_epoch=steps, spec_augment=False,
                        manifest_sha256={"train": train.manifest_sha256, "validation": valid.manifest_sha256})
        (args.output / "recipe.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    dist.barrier()
    best, best_step, waiting, step = math.inf, 0, 0, 0
    started = time.monotonic()
    for epoch in range(recipe.epochs):
        model.train()
        for update in epoch_batches(len(train), recipe, rank, epoch):
            optimizer.zero_grad(set_to_none=True)
            loss_sum = torch.zeros((), device=device)
            lr = optimizer.param_groups[0]["lr"]
            for micro, indices in enumerate(update):
                rows = [train[i] for i in indices]
                # Synchronize gradients on the final microbatch of each update.
                sync = model.no_sync() if micro + 1 < recipe.accumulation else nullcontext()
                with sync:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = model(rows, device) / recipe.accumulation
                    loss.backward()
                loss_sum += loss.detach()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
            dist.all_reduce(loss_sum)
            if not torch.isfinite(loss_sum):
                raise FloatingPointError("Nonfinite training loss")
            optimizer.step()
            schedule.step()
            step += 1
            if rank == 0:
                log(args.output, "training.jsonl", dict(step=step, epoch=step / steps, loss=loss_sum.item() / 2,
                                                        lr=lr, elapsed_seconds=time.monotonic() - started))
            if step % interval and step != total:
                continue
            metrics = evaluate(adapter, valid, recipe, rank, device)
            # Retain the checkpoint with the lowest corpus validation CER.
            if metrics["cer_percent"] < best:
                best, best_step, waiting = metrics["cer_percent"], step, 0
                if rank == 0:
                    tmp = args.output / "best.pt.tmp"
                    torch.save({"step": step, "model": adapter.model.state_dict()}, tmp)
                    tmp.replace(args.output / "best.pt")
            else:
                waiting += 1
            dist.barrier()
            stop = step >= steps and waiting >= 4
            if rank == 0:
                record = dict(step=step, epoch=step / steps, **metrics, best_step=best_step, early_stopped=stop,
                              elapsed_seconds=time.monotonic() - started)
                log(args.output, "validation.jsonl", record)
                print(json.dumps(record), flush=True)
            if stop:
                return


def run(adapter_class, *, recipe=None, catalog=None):
    description = f"Fine-tune {recipe.model}" if recipe else "Fine-tune an ASR model"
    parser = argparse.ArgumentParser(description=description)
    if recipe is None:
        names = {r.model.rsplit("/", 1)[-1]: r for r in catalog.values()}
        selection = parser.add_mutually_exclusive_group(required=True)
        selection.add_argument("--model", type=lambda name: name.rsplit("/", 1)[-1], choices=names)
        selection.add_argument("--index", type=int, choices=catalog, help="Slurm array index")
    parser.add_argument("--data", required=True, type=Path, help="Local dataset directory")
    parser.add_argument("--models", required=True, type=Path, help="Local pretrained models directory")
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    if recipe is None:
        recipe = names[args.model] if args.model is not None else catalog[args.index]
    if "LOCAL_RANK" not in os.environ:
        parser.error("Launch with torchrun --standalone --nproc-per-node=2")
    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 2 or torch.cuda.device_count() != 2:
        raise RuntimeError("Training requires two visible GPUs on one node")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if "H100" not in torch.cuda.get_device_name(device) or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The allocation must provide two BF16-capable H100 GPUs")
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(hours=1))
    try:
        fit(args, recipe, adapter_class, rank, device)
    finally:
        dist.destroy_process_group()
