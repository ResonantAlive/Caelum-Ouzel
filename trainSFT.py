from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import signal
import threading
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from tqdm import tqdm

from data import PackedBatch, SFTPackedBatcher
from model import (
    estimate_parameter_count,
    flash_attention_backend,
    transformer_engine_available,
)
from training_utils import (
    DEFAULT_CONFIG,
    build_grad_scaler,
    build_model,
    configure_console,
    configure_runtime,
    configured_path,
    cosine_lr,
    deep_get,
    get_device,
    load_checkpoint,
    load_model_weights,
    load_tokenizer,
    load_yaml,
    optimizer_to_device,
    perplexity,
    preallocate_cudagraph_grads,
    precision_context,
    project_path,
    resolve_data_files,
    save_checkpoint,
    set_seed,
    token_id,
    transformer_engine_status,
)
from training_dashboard import TrainingDashboard


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Packed single-GPU SFT.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--init", type=Path, help="Pretraining checkpoint.")
    parser.add_argument("--resume", type=Path, help="SFT checkpoint; overrides --init.")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--device", type=str)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fp8", action="store_true")
    parser.add_argument("--te", action="store_true")
    parser.add_argument("--no-fp8", action="store_true")
    parser.add_argument("--no-te", action="store_true")
    parser.add_argument("--max-records", type=int)
    parser.add_argument(
        "--compile",
        action="store_true",
        help="force torch.compile regardless of the YAML default",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="disable torch.compile regardless of the YAML default",
    )
    parser.add_argument("--compile-mode", type=str, default=None)
    parser.add_argument(
        "--compile-capture-scalar-outputs",
        action="store_true",
        help="experimental: capture supported GPU scalar outputs in Dynamo",
    )
    parser.add_argument(
        "--compile-cudagraph-stable-grads",
        action="store_true",
        help="experimental: retain gradient buffers for CUDA Graph replay",
    )
    parser.add_argument("--no-prefetch", action="store_true")
    parser.add_argument("--prefetch-depth", type=int, default=None)
    parser.add_argument("--tokens-per-microbatch", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--keep-last-checkpoints", type=int, default=None)
    parser.add_argument(
        "--benchmark-steps",
        type=int,
        default=0,
        help="run N optimizer steps without eval/checkpoint writes, then exit",
    )
    parser.add_argument(
        "--allow-resume-mismatch",
        action="store_true",
        help="allow resuming a legacy or differently configured run",
    )
    return parser.parse_args()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _identity(payload: dict) -> dict:
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return {"sha256": hashlib.sha256(canonical).hexdigest(), "details": payload}


def _sft_file_identities(data_path: Path) -> list[dict]:
    identities = []
    for index, path in enumerate(resolve_data_files(data_path)):
        stat = path.stat()
        identities.append(
            {
                "index": index,
                "name": path.name,
                "size": stat.st_size,
                "sha256": _sha256_file(path),
            }
        )
    return identities


def to_device(batch: PackedBatch, device: torch.device) -> PackedBatch:
    non_blocking = device.type == "cuda"
    return PackedBatch(
        input_ids=batch.input_ids.to(device, non_blocking=non_blocking),
        targets=batch.targets.to(device, non_blocking=non_blocking),
        position_ids=batch.position_ids.to(device, non_blocking=non_blocking),
        cu_seqlens=batch.cu_seqlens.to(device, non_blocking=non_blocking),
        max_seqlen=batch.max_seqlen,
        valid_len=batch.valid_len,
        loss_mask=batch.loss_mask.to(device, non_blocking=non_blocking),
        source_tokens=batch.source_tokens,
    )


def _snapshot_batcher_state(batcher: SFTPackedBatcher) -> dict:
    state = batcher.state_dict()
    return {
        **state,
        # Values are immutable (document array, mask array, offset) tuples; only
        # the dict itself is mutated as the packer advances.
        "pending": dict(state["pending"]),
    }


class AsyncSFTPackedPrefetcher:
    """Prepare and pin full SFT microbatches while the GPU trains.

    Checkpoints use committed_state rather than the packer's live state:
    queued batches have advanced the producer but have not yet been consumed
    by the training loop. This preserves exact token-level resume semantics.
    """

    def __init__(
        self,
        batcher: SFTPackedBatcher,
        *,
        tokens_per_microbatch: int,
        max_seq_len: int,
        depth: int,
        pin_memory: bool,
    ) -> None:
        self.batcher = batcher
        self.tokens_per_microbatch = int(tokens_per_microbatch)
        self.max_seq_len = int(max_seq_len)
        self.pin_memory = bool(pin_memory)
        self.stop_event = threading.Event()
        self.items: queue.Queue[tuple[PackedBatch, dict] | None] = queue.Queue(
            maxsize=max(1, int(depth))
        )
        self.committed_state = _snapshot_batcher_state(batcher)
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _worker(self) -> None:
        try:
            while not self.stop_event.is_set():
                batch = self.batcher.next_batch(
                    tokens_per_microbatch=self.tokens_per_microbatch,
                    max_seq_len=self.max_seq_len,
                )
                state_after = _snapshot_batcher_state(self.batcher)
                if self.pin_memory:
                    for name in (
                        "input_ids",
                        "targets",
                        "position_ids",
                        "cu_seqlens",
                        "loss_mask",
                    ):
                        setattr(batch, name, getattr(batch, name).pin_memory())
                while not self.stop_event.is_set():
                    try:
                        self.items.put((batch, state_after), timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            if not self.stop_event.is_set():
                self.error = exc
                while not self.stop_event.is_set():
                    try:
                        self.items.put(None, timeout=0.1)
                        break
                    except queue.Full:
                        continue

    def next(self) -> PackedBatch:
        item = self.items.get()
        if item is None:
            raise self.error or RuntimeError("SFT prefetch worker stopped")
        batch, state_after = item
        self.committed_state = state_after
        return batch

    def state_dict(self) -> dict:
        state = self.committed_state
        return {**state, "pending": dict(state["pending"])}

    def close(self) -> None:
        """Discard unconsumed run-ahead batches without advancing checkpoints."""
        self.stop_event.set()
        while True:
            try:
                self.items.get_nowait()
            except queue.Empty:
                break
        self.thread.join(timeout=30.0)
        if self.thread.is_alive():
            raise RuntimeError("SFT prefetch worker did not stop within 30 seconds")


def _training_flops(model_config, batch: PackedBatch) -> float:
    """Stable useful-model FLOP estimate for SFT throughput comparisons."""
    counts = estimate_parameter_count(model_config)
    linear = 6.0 * counts["active"] * batch.valid_len
    lengths = batch.cu_seqlens[1:].to(torch.int64) - batch.cu_seqlens[:-1].to(
        torch.int64
    )
    attention = (
        6.0
        * model_config.n_layer
        * model_config.n_embd
        * int(lengths.square().sum())
    )
    return linear + attention


@torch.no_grad()
def evaluate(
    model,
    batcher: SFTPackedBatcher,
    *,
    batches: int,
    tokens_per_microbatch: int,
    max_seq_len: int,
    device: torch.device,
    config: dict,
    fp8_enabled: bool,
) -> float:
    if not batcher.val_docs or batches <= 0:
        return float("nan")
    model.eval()
    loss_sum = torch.zeros((), device=device)
    supervised_tokens = 0
    for _ in range(batches):
        cpu_batch = batcher.next_batch(
            tokens_per_microbatch=tokens_per_microbatch,
            max_seq_len=max_seq_len,
            split="val",
        )
        supervised = int(cpu_batch.loss_mask.sum())
        if not supervised:
            continue
        batch = to_device(cpu_batch, device)
        with precision_context(device, config, fp8_enabled=fp8_enabled):
            output = model(
                batch.input_ids,
                batch.targets,
                position_ids=batch.position_ids,
                cu_seqlens=batch.cu_seqlens,
                max_seqlen=batch.max_seqlen,
                valid_len=batch.valid_len,
                loss_mask=batch.loss_mask,
                return_logits=False,
                sparse_loss=True,
            )
        loss_sum += output.lm_loss.detach() * supervised
        supervised_tokens += supervised
    model.train()
    return float(loss_sum / supervised_tokens) if supervised_tokens else float("nan")


def main() -> None:
    configure_console()
    args = parse_args()
    config = load_yaml(args.config)
    configure_runtime(config)
    seed = int(deep_get(config, "training", "seed", default=1337)) + 10
    set_seed(seed)
    device = get_device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    tokenizer_path = args.tokenizer or configured_path(
        config, "tokenizer_path", "tokenizer/tokenizer.json", smoke=args.smoke
    )
    data_path = args.data or configured_path(
        config, "sft_data_path", "dataset/SFT", smoke=args.smoke
    )
    tokenizer = load_tokenizer(tokenizer_path)
    tokenizer_sha256 = _sha256_file(project_path(tokenizer_path))
    pad_id = token_id(tokenizer, "<|pad|>", fallback=0)
    eos_id = token_id(tokenizer, "<|eos|>")
    section = config["sft"]
    smoke = config.get("smoke", {})
    max_records = args.max_records
    if args.smoke and max_records is None:
        max_records = int(smoke.get("max_records", 16))
    val_records = (
        min(2, max(0, (max_records or 3) - 1))
        if args.smoke
        else int(section.get("val_records", 300))
    )

    batcher = SFTPackedBatcher(
        data_path,
        tokenizer,
        pad_id=pad_id,
        eos_id=eos_id,
        val_records=val_records,
        max_records=max_records,
        seed=seed,
    )
    eval_batcher = SFTPackedBatcher(
        data_path,
        tokenizer,
        pad_id=pad_id,
        eos_id=eos_id,
        val_records=val_records,
        max_records=max_records,
        seed=seed,
    )
    tokens_per_microbatch = (
        int(args.tokens_per_microbatch or smoke.get("tokens_per_microbatch", 64))
        if args.smoke
        else int(args.tokens_per_microbatch or section.get("tokens_per_microbatch", 8192))
    )
    grad_accum = (
        int(args.grad_accum or smoke.get("gradient_accumulation_steps", 1))
        if args.smoke
        else int(args.grad_accum or section.get("gradient_accumulation_steps", 8))
    )
    max_seq_len = (
        int(args.max_seq_len or smoke.get("max_seq_len", 32))
        if args.smoke
        else int(args.max_seq_len or section.get("max_seq_len", 4096))
    )
    if min(tokens_per_microbatch, grad_accum, max_seq_len) <= 0:
        raise ValueError("tokens-per-microbatch, grad-accum and max-seq-len must be positive")
    epochs = 1 if args.smoke else int(section.get("epochs", 1))
    tokens_per_step = tokens_per_microbatch * grad_accum
    target_packed_tokens = batcher.total_tokens * epochs
    max_steps = max(
        1,
        math.ceil(target_packed_tokens / tokens_per_step),
    )

    fp8_enabled = (
        (
            bool(deep_get(config, "precision", "fp8", default=False))
            or args.fp8
        )
        and not args.no_fp8
        and not args.smoke
    )
    if fp8_enabled and args.no_te:
        raise SystemExit("FP8 requires Transformer Engine; --no-te is incompatible")
    if fp8_enabled:
        available, reason = transformer_engine_status()
        if not available:
            raise SystemExit(f"FP8 requested but unavailable: {reason}")
    configured_te = bool(
        deep_get(config, "model", "use_transformer_engine", default=False)
    )
    use_te = (
        (configured_te or args.te or fp8_enabled)
        and not args.no_te
        and not args.smoke
    )
    if use_te:
        if device.type != "cuda":
            raise SystemExit("Transformer Engine training requires a CUDA device")
        if not transformer_engine_available():
            raise SystemExit("Transformer Engine was requested but could not be imported")
    model = build_model(
        config,
        tokenizer,
        smoke=args.smoke,
        use_transformer_engine=use_te,
    ).to(device)
    raw_model = model

    default_init = (
        Path(smoke.get("base_out_dir", "All-checkpoints/smoke/base")) / "last.pt"
        if args.smoke
        else Path(config["project"].get("checkpoints_dir", "All-checkpoints"))
        / "base"
        / "last.pt"
    )
    init_path = args.init or default_init
    if not args.resume:
        load_model_weights(model, init_path, tokenizer_sha256=tokenizer_sha256)

    optimizer = model.configure_optimizers(
        weight_decay=float(section.get("weight_decay", 0.05)),
        learning_rate=float(section.get("learning_rate", 1e-5)),
        betas=tuple(float(x) for x in section.get("betas", (0.9, 0.95))),
        eps=float(section.get("eps", 1e-8)),
        fused=device.type == "cuda",
    )
    scaler = build_grad_scaler(device, config)
    run_identity = _identity(
        {
            "kind": "sft",
            "tokenizer_sha256": tokenizer_sha256,
            "data_files": _sft_file_identities(data_path),
            "model": raw_model.config.to_dict(),
            "precision": config.get("precision", {}),
            "fp8_enabled": fp8_enabled,
            "use_transformer_engine": use_te,
            "seed": seed,
            "max_records": max_records,
            "val_records": val_records,
            "epochs": epochs,
            "tokens_per_microbatch": tokens_per_microbatch,
            "gradient_accumulation_steps": grad_accum,
            "max_seq_len": max_seq_len,
            "optimizer_schedule": {
                key: section.get(key)
                for key in (
                    "learning_rate",
                    "min_lr",
                    "warmup_ratio",
                    "weight_decay",
                    "betas",
                    "eps",
                    "grad_clip",
                )
            },
        }
    )
    start_step = 0
    tokens_seen = 0
    packed_tokens_seen = 0
    if args.resume:
        start_step, tokens_seen, extra = load_checkpoint(
            args.resume,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
        )
        saved_identity = extra.get("run_identity")
        if (
            not isinstance(saved_identity, dict)
            or saved_identity.get("sha256") != run_identity["sha256"]
        ) and not args.allow_resume_mismatch:
            saved = (
                "<legacy checkpoint: missing>"
                if not isinstance(saved_identity, dict)
                else str(saved_identity.get("sha256", "<invalid>"))
            )
            raise ValueError(
                "checkpoint run identity mismatch: "
                f"saved={saved}, current={run_identity['sha256']}; "
                "pass --allow-resume-mismatch only if this is intentional"
            )
        optimizer_to_device(optimizer, device)
        if extra.get("batcher") is not None:
            batcher.load_state_dict(extra["batcher"])
        if extra.get("eval_batcher") is not None:
            eval_batcher.load_state_dict(extra["eval_batcher"])
        # Older checkpoints only contain full accumulation steps.
        packed_tokens_seen = int(
            extra.get(
                "packed_tokens_seen",
                min(
                    batcher.total_tokens * epochs,
                    start_step * tokens_per_microbatch * grad_accum,
                ),
            )
        )

    if bool(deep_get(config, "runtime", "allow_packed_sdpa_cuda", default=False)):
        raw_model.config.require_flash_attn_for_packing = False

    if (
        device.type == "cuda"
        and flash_attention_backend() == "unavailable"
        and raw_model.config.require_flash_attn_for_packing
    ):
        raise SystemExit("packed CUDA SFT requires FlashAttention 2")

    compile_enabled = (
        (
            bool(
                section.get(
                    "compile",
                    deep_get(config, "training", "compile", default=False),
                )
            )
            or args.compile
        )
        and not args.no_compile
        and not args.smoke
    )
    compile_mode: str | None = None
    if compile_enabled:
        capture_scalar_outputs = bool(
            args.compile_capture_scalar_outputs
            or section.get(
                "compile_capture_scalar_outputs",
                deep_get(
                    config,
                    "training",
                    "compile_capture_scalar_outputs",
                    default=False,
                ),
            )
        )
        if capture_scalar_outputs:
            torch._dynamo.config.capture_scalar_outputs = True
            print("torch.compile: capture_scalar_outputs=True", flush=True)
        compile_mode = str(
            args.compile_mode
            or section.get(
                "compile_mode",
                deep_get(config, "training", "compile_mode", default="default"),
            )
        )
        print(f"compiling model with torch.compile(mode={compile_mode!r})", flush=True)
        model = torch.compile(raw_model, mode=compile_mode)

    cudagraph_stable_grads = bool(args.compile_cudagraph_stable_grads)
    if cudagraph_stable_grads:
        if not compile_enabled:
            raise ValueError("--compile-cudagraph-stable-grads requires --compile")
        if compile_mode and "no-cudagraphs" in compile_mode:
            raise ValueError(
                "--compile-cudagraph-stable-grads requires a CUDA-Graph-capable "
                "compile mode"
            )
        preallocate_cudagraph_grads(raw_model)
        print("torch.compile: CUDA-Graph stable grad buffers preallocated", flush=True)

    out_dir = args.out_dir or (
        Path(smoke.get("sft_out_dir", "All-checkpoints/smoke/sft"))
        if args.smoke
        else Path(config["project"].get("checkpoints_dir", "All-checkpoints")) / "sft"
    )
    warmup = max(1, int(max_steps * float(section.get("warmup_ratio", 0.03))))
    save_interval = 1 if args.smoke else int(section.get("save_interval", 250))
    eval_interval = 0 if args.smoke else int(section.get("eval_interval", 100))
    log_interval = max(
        1,
        int(
            args.log_interval
            if args.log_interval is not None
            else section.get(
                "log_interval",
                deep_get(config, "training", "log_interval", default=1),
            )
        ),
    )
    keep_last = int(
        args.keep_last_checkpoints
        if args.keep_last_checkpoints is not None
        else deep_get(config, "training", "keep_last_checkpoints", default=2)
    )
    dashboard = TrainingDashboard(
        out_dir,
        enabled=bool(deep_get(config, "runtime", "loss_dashboard", default=True)) and not args.smoke,
        port=int(deep_get(config, "runtime", "loss_dashboard_port", default=6006)),
    )
    if keep_last < 1:
        raise ValueError("keep-last-checkpoints must be at least one")
    use_prefetch = device.type == "cuda" and not args.no_prefetch and not args.smoke
    prefetch_depth = max(
        1,
        int(
            args.prefetch_depth
            if args.prefetch_depth is not None
            else deep_get(config, "runtime", "prefetch_batches", default=3)
        ),
    )

    def start_prefetcher() -> AsyncSFTPackedPrefetcher | None:
        if not use_prefetch:
            return None
        return AsyncSFTPackedPrefetcher(
            batcher,
            tokens_per_microbatch=tokens_per_microbatch,
            max_seq_len=max_seq_len,
            depth=prefetch_depth,
            pin_memory=bool(deep_get(config, "runtime", "pin_memory", default=True)),
        )

    prefetcher = start_prefetcher()

    def committed_batcher_state() -> dict:
        return (
            prefetcher.state_dict()
            if prefetcher is not None
            else _snapshot_batcher_state(batcher)
        )

    stop = {"requested": False}

    def request_stop(signum, frame) -> None:
        stop["requested"] = True

    for sig in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
        if sig is not None:
            try:
                signal.signal(sig, request_stop)
            except (OSError, ValueError):
                pass

    print(
        f"SFT records={len(batcher.train_docs):,} tokens={batcher.total_tokens:,} "
        f"min_steps={max_steps:,} fp8={fp8_enabled} flash={flash_attention_backend()} "
        f"compile={compile_enabled} prefetch={prefetcher is not None}",
        flush=True,
    )
    model.train()
    benchmark_steps = max(0, int(args.benchmark_steps))
    if benchmark_steps:
        print(
            f"benchmark mode: up to {benchmark_steps} optimizer steps; "
            "evaluation and checkpoint writes are disabled",
            flush=True,
        )
    progress = (
        tqdm(total=benchmark_steps, desc="sft")
        if benchmark_steps
        else tqdm(total=target_packed_tokens, initial=packed_tokens_seen, unit="tok", desc="sft")
    )
    last_val = float("nan")
    wall_start = time.perf_counter()
    session_compute_tokens = 0

    def checkpoint_extra() -> dict:
        return {
            "batcher": committed_batcher_state(),
            "eval_batcher": eval_batcher.state_dict(),
            "packed_tokens_seen": packed_tokens_seen,
            "init_checkpoint": str(init_path),
            "run_identity": run_identity,
        }

    stopped_for_nonfinite = False
    step = start_step
    while packed_tokens_seen < target_packed_tokens and (
        not benchmark_steps or step - start_step < benchmark_steps
    ):
        if stop["requested"]:
            if not benchmark_steps:
                save_checkpoint(
                    out_dir,
                    model=raw_model,
                    optimizer=optimizer,
                    step=step,
                    tokens_seen=tokens_seen,
                    extra=checkpoint_extra(),
                    keep_last=keep_last,
                    scaler=scaler,
                )
            break
        remaining_packed = target_packed_tokens - packed_tokens_seen
        full_step = remaining_packed >= tokens_per_step
        if prefetcher is not None and not full_step:
            # A partial final step cannot consume fixed-size prefetched items.
            # Rewind only the producer's unconsumed run-ahead, then pack the
            # epoch tail synchronously with its exact token count.
            committed = prefetcher.state_dict()
            prefetcher.close()
            prefetcher = None
            batcher.load_state_dict(committed)
        lr = cosine_lr(
            packed_tokens_seen // tokens_per_step,
            max_steps,
            warmup,
            float(section.get("learning_rate", 1e-5)),
            float(section.get("min_lr", 1e-6)),
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=not cudagraph_stable_grads)
        step_batcher_state = committed_batcher_state()
        step_tokens_seen = tokens_seen
        step_packed_tokens_seen = packed_tokens_seen
        loss_total = torch.zeros((), device=device)
        lm_loss_total = torch.zeros((), device=device)
        supervised = 0
        step_flops = 0.0
        cpu_batches: list[PackedBatch] = []
        microbatch_supervised: list[int] = []
        microbatch_packed: list[int] = []
        should_log = (
            (step + 1) % log_interval == 0
            or remaining_packed <= tokens_per_step
            or (benchmark_steps and step + 1 - start_step == benchmark_steps)
            or (
                not benchmark_steps
                and eval_interval
                and (step + 1) % eval_interval == 0
            )
        )
        if device.type == "cuda" and should_log:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        elif device.type != "cuda" and should_log:
            cpu_step_start = time.perf_counter()
        for _ in range(grad_accum):
            if remaining_packed <= 0:
                break
            cpu_batch = (
                prefetcher.next()
                if prefetcher is not None
                else batcher.next_batch(
                    tokens_per_microbatch=tokens_per_microbatch,
                    max_seq_len=max_seq_len,
                    max_source_tokens=remaining_packed,
                )
            )
            batch_supervised = int(cpu_batch.loss_mask.sum())
            cpu_batches.append(cpu_batch)
            microbatch_supervised.append(batch_supervised)
            microbatch_packed.append(cpu_batch.valid_len)
            supervised += batch_supervised
            step_flops += _training_flops(raw_model.config, cpu_batch)
            packed_tokens_seen += cpu_batch.source_tokens
            remaining_packed -= cpu_batch.source_tokens

        # The model reports a mean CE for each packed microbatch. Weighting by
        # its supervised-token count makes this exactly the mean over the whole
        # (possibly partial) optimizer step, instead of over-weighting short
        # assistant responses. Router regularizers are instead weighted by all
        # packed tokens, because routing also happens on prompt/system tokens.
        supervised_denominator = max(1, supervised)
        packed_denominator = max(
            1,
            sum(microbatch_packed),
        )
        for micro_step, (cpu_batch, batch_supervised, packed_count) in enumerate(
            zip(cpu_batches, microbatch_supervised, microbatch_packed)
        ):
            batch = to_device(cpu_batch, device)
            if fp8_enabled:
                batch = batch.pad_for_fp8(pad_id)
            with precision_context(device, config, fp8_enabled=fp8_enabled):
                output = model(
                    batch.input_ids,
                    batch.targets,
                    position_ids=batch.position_ids,
                    cu_seqlens=batch.cu_seqlens,
                    max_seqlen=batch.max_seqlen,
                    valid_len=batch.valid_len,
                    loss_mask=batch.loss_mask,
                    return_logits=False,
                    sparse_loss=True,
                    is_first_microbatch=(micro_step == 0),
                    collect_router_metrics=False,
                )
                supervised_weight = batch_supervised / supervised_denominator
                packed_weight = packed_count / packed_denominator
                loss = (
                    output.lm_loss * supervised_weight
                    + raw_model.config.router_aux_loss_coef
                    * output.router_aux_loss
                    * packed_weight
                    + raw_model.config.router_z_loss_coef
                    * output.router_z_loss
                    * packed_weight
                )
            scaler.scale(loss).backward()
            loss_total += loss.detach()
            if should_log:
                lm_loss_total += output.lm_loss.detach() * supervised_weight
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            raw_model.parameters(), float(section.get("grad_clip", 1.0)), foreach=True
        )
        finite = bool(torch.isfinite(grad_norm))
        if not finite:
            stopped_for_nonfinite = True
            optimizer.zero_grad(set_to_none=not cudagraph_stable_grads)
            scaler.update()
            if prefetcher is not None:
                prefetcher.close()
                prefetcher = None
            batcher.load_state_dict(step_batcher_state)
            tokens_seen = step_tokens_seen
            packed_tokens_seen = step_packed_tokens_seen
            if benchmark_steps:
                print(
                    "Non-finite gradient stopped the SFT benchmark before checkpointing.",
                    flush=True,
                )
                break
            emergency_extra = checkpoint_extra()
            emergency_extra["emergency"] = {
                "reason": "nonfinite_grad_norm",
                "grad_norm": float(grad_norm),
                "failed_optimizer_step": step + 1,
                "data_state_rewound": True,
            }
            emergency_path = save_checkpoint(
                out_dir,
                model=raw_model,
                optimizer=optimizer,
                step=step,
                tokens_seen=tokens_seen,
                extra=emergency_extra,
                keep_last=keep_last,
                scaler=scaler,
                checkpoint_prefix="emergency_nonfinite",
            )
            print(
                "non-finite gradient detected; the failed step was not counted, "
                f"its data cursor was rewound, and an emergency checkpoint was "
                f"saved to {emergency_path}",
                flush=True,
            )
            break
        scaler.step(optimizer)
        scaler.update()
        tokens_seen += supervised
        step_packed_tokens = sum(microbatch_packed)
        session_compute_tokens += step_packed_tokens
        if device.type == "cuda" and should_log:
            end_event.record()
            end_event.synchronize()
            step_seconds = start_event.elapsed_time(end_event) / 1000.0
        elif device.type != "cuda" and should_log:
            step_seconds = time.perf_counter() - cpu_step_start

        did_eval = bool(
            not benchmark_steps
            and eval_interval
            and (step + 1) % eval_interval == 0
        )
        if did_eval:
            last_val = evaluate(
                model,
                eval_batcher,
                batches=min(20, max(1, len(eval_batcher.val_docs))),
                tokens_per_microbatch=tokens_per_microbatch,
                max_seq_len=max_seq_len,
                device=device,
                config=config,
                # Keep validation from changing the training FP8 amax history.
                fp8_enabled=False,
            )
        if should_log:
            logged_loss = float(loss_total)
            logged_lm_loss = float(lm_loss_total) if supervised else None
            logged_val = None if not did_eval or math.isnan(last_val) else last_val
            compute_tokens_per_second = step_packed_tokens / max(step_seconds, 1e-9)
            useful_tflops = step_flops / max(step_seconds, 1e-9) / 1e12
            end_to_end_tokens_per_second = (
                session_compute_tokens
                / max(time.perf_counter() - wall_start, 1e-9)
            )
            dashboard.log(
                stage="sft",
                step=step + 1,
                tokens=tokens_seen,
                loss=logged_loss,
                lm_loss=logged_lm_loss,
                val_loss=logged_val,
                ppl=perplexity(logged_lm_loss),
                val_ppl=perplexity(logged_val),
                grad_norm=float(grad_norm),
                compute_tokens_per_second=compute_tokens_per_second,
                end_to_end_tokens_per_second=end_to_end_tokens_per_second,
                useful_model_tflops=useful_tflops,
                mfu_numerator_tflops=useful_tflops,
                # Hybrid FP8/BF16 SFT has no truthful single peak denominator;
                # measure HFU with Nsight rather than inventing a percentage.
                hfu_percent=None,
            )
            progress.set_postfix(
                loss=f"{logged_loss:.4f}",
                grad=f"{float(grad_norm):.3f}",
                tok_s=(
                    f"{compute_tokens_per_second / 1000:.1f}k/"
                    f"{end_to_end_tokens_per_second / 1000:.1f}k-e2e"
                ),
                tflops=f"{useful_tflops:.0f}",
                supervised=supervised,
                val="n/a" if math.isnan(last_val) else f"{last_val:.4f}",
            )

        if not benchmark_steps and (
            (save_interval > 0 and (step + 1) % save_interval == 0)
            or packed_tokens_seen >= target_packed_tokens
        ):
            save_checkpoint(
                out_dir,
                model=raw_model,
                optimizer=optimizer,
                step=step + 1,
                tokens_seen=tokens_seen,
                extra=checkpoint_extra(),
                keep_last=keep_last,
                scaler=scaler,
            )
        step += 1
        progress.update(1 if benchmark_steps else packed_tokens_seen - step_packed_tokens_seen)

    progress.close()
    if prefetcher is not None:
        prefetcher.close()
    dashboard.close()
    if stopped_for_nonfinite:
        raise SystemExit("Training stopped because a gradient was non-finite.")

if __name__ == "__main__":
    main()
