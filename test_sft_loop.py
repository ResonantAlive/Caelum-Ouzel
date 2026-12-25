from __future__ import annotations

import json
import sys
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, models, pre_tokenizers

import data
import trainSFT


def run_sft(tmp_path, options, *, nonfinite=False):
    tokenizer = Tokenizer(
        models.WordLevel({"<unk>": 0, "question": 1, "answer": 2}, unk_token="<unk>")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(["<|user|>", "<|assistant|>", "<|eos|>"])
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    dataset = tmp_path / "sft.jsonl"
    dataset.write_text(json.dumps({"prompt": "question", "response": "answer"}) + "\n",
                       encoding="utf-8")
    argv = [
        "trainSFT.py", "--smoke", "--device", "cpu", "--tokenizer", str(tokenizer_path),
        "--data", str(dataset), "--out-dir", str(tmp_path / "training"), *options,
    ]
    project_path = data.project_path
    with (
        patch.object(sys, "argv", argv),
        patch.object(data, "project_path", side_effect=lambda path: (
            tmp_path / ".cache" if path == ".cache" else project_path(path)
        )),
        patch.object(trainSFT, "configure_runtime"),
        patch.object(trainSFT, "load_model_weights"),
        patch.object(trainSFT, "save_checkpoint") as save,
        patch.object(trainSFT, "TrainingDashboard") as dashboard,
        patch("torch.nn.utils.clip_grad_norm_", return_value=torch.tensor(
            float("nan") if nonfinite else 1.0
        )),
    ):
        try:
            trainSFT.main()
        except SystemExit as error:
            exit_status = error.code
        else:
            exit_status = 0
    return exit_status, [call.kwargs for call in save.call_args_list], dashboard


def test_nonfinite_sft_benchmark_never_saves_checkpoint(tmp_path):
    status, saves, _ = run_sft(tmp_path, ["--benchmark-steps", "1"], nonfinite=True)
    assert "non-finite" in status
    assert not saves


def test_sft_perplexity_uses_only_language_model_loss(tmp_path):
    import math

    _, _, dashboard = run_sft(tmp_path, [])
    metrics = dashboard.return_value.log.call_args.kwargs
    assert metrics["loss"] > metrics["lm_loss"]
    assert metrics["ppl"] == math.exp(metrics["lm_loss"])


def test_bf16_sft_with_te_does_not_check_fp8_support():
    from types import SimpleNamespace
    import pytest

    class ReachedModelConstruction(Exception):
        pass

    with (
        patch.object(sys, "argv", ["trainSFT.py", "--no-fp8", "--te"]),
        patch.object(trainSFT, "configure_runtime"),
        patch.object(trainSFT, "get_device", return_value=torch.device("cuda:0")),
        patch.object(torch.cuda, "set_device"),
        patch.object(trainSFT, "load_tokenizer"),
        patch.object(trainSFT, "_sha256_file", return_value="fixture"),
        patch.object(trainSFT, "token_id", return_value=0),
        patch.object(trainSFT, "SFTPackedBatcher", return_value=SimpleNamespace(total_tokens=1)),
        patch.object(trainSFT, "transformer_engine_status", return_value=(False, "no FP8")),
        patch.object(trainSFT, "transformer_engine_available", return_value=True),
        patch.object(trainSFT, "build_model", side_effect=ReachedModelConstruction),
        pytest.raises(ReachedModelConstruction),
    ):
        trainSFT.main()
