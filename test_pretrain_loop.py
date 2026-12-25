from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, models

import train
from test_data_formats import _close_corpora, _write_corpus


def run_pretrain(
    tmp_path, options, *, nonfinite=False, lengths=(9,) * 4, config=None,
    default_target=16,
):
    corpus_path = _write_corpus(tmp_path, "fixture", list(lengths))
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        "val_docs_per_corpus: 0\ncorpora:\n  - path: fixture\n",
        encoding="utf-8",
    )
    tokenizer = Tokenizer(models.WordLevel({"<unk>": 0}, unk_token="<unk>"))
    tokenizer.add_tokens([f"word{i}" for i in range(999)])
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    argv = [
        "train.py", "--smoke", "--device", "cpu", "--manifest", str(manifest),
        "--tokenizer", str(tokenizer_path), "--out-dir", str(tmp_path / "training"),
        "--document-shuffle-buffer", "0", "--tokens-per-microbatch", "8",
        *(["--target-tokens", str(default_target)] if default_target is not None else []),
        *options,
    ]
    samplers = []
    factory = train.PretrainPackedBatcher

    def create_sampler(*args, **kwargs):
        sampler = factory(*args, **kwargs)
        samplers.extend(sampler.corpora)
        return sampler

    with (
        patch.object(sys, "argv", argv),
        patch.object(train, "load_yaml", return_value=config or train.load_yaml()),
        patch.object(train, "configure_runtime"),
        patch.object(train, "PretrainPackedBatcher", side_effect=create_sampler),
        patch.object(train, "save_checkpoint") as save,
        patch.object(train, "TrainingDashboard") as dashboard,
        patch("torch.nn.utils.clip_grad_norm_", return_value=torch.tensor(
            float("nan") if nonfinite else 1.0
        )),
    ):
        try:
            train.main()
        except SystemExit as error:
            exit_status = error.code
        else:
            exit_status = 0
        finally:
            _close_corpora(samplers)
    return exit_status, [call.kwargs for call in save.call_args_list], dashboard


def test_nonfinite_pretrain_checkpoint_rewinds_unprefetched_sampler(tmp_path):
    status, saves, _ = run_pretrain(tmp_path, ["--no-corpus-refresh"], nonfinite=True)
    assert "non-finite" in status
    checkpoint, = saves
    assert checkpoint["step"] == checkpoint["tokens_seen"] == 0
    sampler = checkpoint["extra"]["batcher"]
    assert sampler["source_prediction_tokens"] == {"fixture": 0}
    assert sampler["source_documents"] == {"fixture": 0}
    assert sampler["pending"]["train"] == {"fixture": None}


def test_benchmark_wall_limit_never_saves_a_checkpoint(tmp_path):
    status, saves, _ = run_pretrain(
        tmp_path, ["--benchmark-steps", "2", "--max-wall-hours", "0"],
    )
    assert status == 0
    assert not saves


def test_exhausted_pretrain_saves_with_incomplete_step_rewound(tmp_path):
    status, saves, _ = run_pretrain(
        tmp_path, ["--grad-accum", "2", "--target-tokens", "48"], lengths=(9,) * 3,
    )
    assert "Training data ran out" in status
    checkpoint, = saves
    assert checkpoint["step"] == 1
    assert checkpoint["tokens_seen"] == 16
    assert checkpoint["extra"]["batcher"]["source_prediction_tokens"] == {"fixture": 16}


def test_pretrain_rejects_invalid_batch_and_context_sizes(tmp_path):
    import pytest

    for index, option in enumerate(("--grad-accum", "--tokens-per-microbatch", "--max-seq-len")):
        for value in ("-1", "0"):
            directory = tmp_path / f"{index}-{value}"
            directory.mkdir()
            with pytest.raises(ValueError, match="must be positive"):
                run_pretrain(directory, [option, value])


def test_pretrain_respects_token_budget_below_full_accumulation(tmp_path):
    status, saves, _ = run_pretrain(
        tmp_path, ["--no-corpus-refresh", "--target-tokens", "17", "--grad-accum", "4"],
        lengths=(9, 9, 2),
    )
    assert status == 0
    checkpoint, = saves
    assert checkpoint["step"] == 1
    assert checkpoint["tokens_seen"] == 17
    assert checkpoint["extra"]["batcher"]["source_prediction_tokens"] == {"fixture": 17}


def test_zero_spend_does_not_start_training(tmp_path):
    import pytest

    with pytest.raises(ValueError, match="must exceed the reserved amount"):
        run_pretrain(tmp_path, [
            "--budget-cny", "2",
            "--reserve-cny", "2", "--price-per-hour", "1",
            "--measured-tokens-per-second", "100",
        ], default_target=None)


def test_save_interval_zero_only_saves_final_step(tmp_path):
    config = train.load_yaml()
    config["training"]["save_interval"] = 0
    status, saves, _ = run_pretrain(tmp_path, [], config=config)
    assert status == 0
    assert [checkpoint["step"] for checkpoint in saves] == [2]


def test_cpt_wall_limit_preserves_one_pass_default():
    import trainCPT

    args = [
        "trainCPT.py", "--manifest", "manifest.yaml", "--init", "base.pt",
        "--max-wall-hours", "1",
    ]
    with patch.object(sys, "argv", args), patch.object(train, "main") as main:
        received = []
        main.side_effect = lambda: received.extend(sys.argv)
        trainCPT.main()
    assert "--one-epoch" in received
    assert received[received.index("--max-wall-hours") + 1] == "1"


def test_pretrain_perplexity_uses_only_language_model_loss(tmp_path):
    import math

    _, _, dashboard = run_pretrain(tmp_path, [])
    metrics = dashboard.return_value.log.call_args.kwargs
    assert metrics["loss"] > metrics["lm_loss"]
    assert metrics["ppl"] == math.exp(metrics["lm_loss"])
