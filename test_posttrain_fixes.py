from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import trainDPO


def run_dpo(*, epochs=1, eval_interval=0, reference_batch_size=2, tf32=True):
    """Exercise the real accumulation, optimizer and logging loop without disk I/O."""
    section = dict(
        epochs=epochs, batch_size=2, gradient_accumulation_steps=2,
        eval_interval=eval_interval, log_interval=10, beta=1.0, learning_rate=1.0,
    )
    section["reference_batch_size"] = reference_batch_size
    config = {
        "dpo": section, "project": {}, "runtime": {"loss_dashboard": False},
        "precision": {"tf32": tf32},
    }
    dataset = trainDPO.DPODataset.__new__(trainDPO.DPODataset)
    dataset.examples = [(([i], [1]), ([i], [0])) for i in range(3)]
    dataset.split_off_val = Mock(return_value=None)
    policy = torch.nn.Module()
    policy.scores = torch.nn.Parameter(torch.zeros(3))
    policy.config = SimpleNamespace(
        router_jitter=0.0, router_aux_loss_coef=0.0, router_z_loss_coef=0.0
    )
    policy.configure_optimizers = lambda **kw: torch.optim.SGD(
        policy.parameters(), lr=kw["learning_rate"]
    )

    def forward_logps(model, inputs, labels, *args, **kwargs):
        scores = model.scores[inputs[:, 0]] * labels[:, 0]
        return scores, SimpleNamespace(router_aux_loss=0.0, router_z_loss=0.0)

    dashboard = Mock()
    with ExitStack() as stack:
        stack.enter_context(patch("sys.argv", ["trainDPO.py", "--init", __file__]))
        stack.enter_context(patch.object(trainDPO, "forward_logps", forward_logps))
        for name, result in {
            "configure_console": None, "configure_runtime": None,
            "set_seed": None, "load_yaml": config, "get_device": torch.device("cpu"),
            "load_tokenizer": None, "token_id": 0, "DPODataset": dataset,
            "build_model": policy, "reference_execution_identity": {},
            "tokenizer_identity": {"size": 0, "sha256": "fixture"}, "checkpoint_identity": {},
            "pin_reference_checkpoint": {"path": __file__, "size": 0, "sha256": ""},
            "load_model_weights": None, "load_or_build_reference_cache": torch.zeros(3, 2),
            "TrainingDashboard": dashboard, "save_checkpoint": None,
            "evaluate": (0.75, 0.25),
        }.items():
            stack.enter_context(patch.object(trainDPO, name, return_value=result))
        stack.enter_context(patch.object(trainDPO.signal, "signal"))
        trainDPO.main()
        cache_key = trainDPO.load_or_build_reference_cache.call_args.kwargs["cache_key"]
    return policy.scores.detach(), [call.kwargs for call in dashboard.log.call_args_list], cache_key


def test_dpo_partial_microbatch_weights_each_pair_equally():
    scores, _, _ = run_dpo()
    # At zero margin each pair contributes -1/2 to the gradient, divided by 3.
    torch.testing.assert_close(scores, torch.full((3,), 1 / 6))


def test_dpo_logs_validation_between_log_steps():
    _, records, _ = run_dpo(epochs=3, eval_interval=2)
    assert [record["step"] for record in records] == [2, 3]
    assert records[0]["val_loss"] == 0.75
    assert records[0]["val_reward_accuracy"] == 0.25
    assert records[1]["val_loss"] is None
    assert records[1]["val_reward_accuracy"] is None


def test_dpo_does_not_report_pair_loss_as_token_perplexity():
    _, records, _ = run_dpo(epochs=2, eval_interval=1)
    for record in records:
        assert record["loss"] > 0
        assert record["val_loss"] > 0
        assert record.get("ppl") is None
        assert record.get("val_ppl") is None


class CharacterTokenizer:
    def encode(self, text):
        return SimpleNamespace(ids=list(map(ord, text)))


def test_dpo_discards_pairs_with_an_identical_truncated_response():
    from training_utils import format_prompt

    records = [
        {"prompt": "Q", "chosen": "ab0", "rejected": "ab1"},
        {"prompt": "Q", "chosen": "ab0", "rejected": "ac1"},
    ]
    with patch("data.resolve_data_files", return_value=[Path("dummy")]), patch(
        "data.iter_jsonl", return_value=records
    ):
        dataset = trainDPO.DPODataset(
            "dummy", CharacterTokenizer(), max_seq_len=len(format_prompt("Q")) + 1,
            max_records=None,
        )
    assert len(dataset) == 1
    chosen, rejected = dataset[0]
    assert chosen[1][-1] == ord("b")
    assert rejected[1][-1] == ord("c")


def test_dpo_message_prompt_and_completion_histories_share_context():
    from training_utils import extract_dpo_triplet

    prompt = [{"role": "system", "content": "rules"}, {"role": "user", "content": "Q"}]
    chosen = {"role": "assistant", "content": "good"}
    rejected = {"role": "assistant", "content": "bad"}
    rendered = "<|system|>\nrules\n<|user|>\nQ"
    assert extract_dpo_triplet(
        {"prompt": prompt, "chosen": [chosen], "rejected": [rejected]}
    ) == (rendered, "good", "bad")
    assert extract_dpo_triplet(
        {"chosen": [chosen], "rejected": [*prompt, rejected]}
    ) == (rendered, "good", "bad")
    different = [{"role": "user", "content": "different"}]
    assert extract_dpo_triplet(
        {"chosen": [*prompt, chosen], "rejected": [*different, rejected]}
    ) == (None, None, None)
    assert extract_dpo_triplet(
        {"prompt": different, "chosen": [*prompt, chosen], "rejected": "bad"}
    ) == (None, None, None)


def test_sft_evaluation_with_no_supervision_reports_nan():
    import math

    import trainSFT

    model = Mock()
    batcher = Mock(val_docs=[object()])
    batcher.next_batch.return_value = SimpleNamespace(loss_mask=torch.zeros(2))
    result = trainSFT.evaluate(
        model, batcher, batches=1, tokens_per_microbatch=2, max_seq_len=2,
        device=torch.device("cpu"), config={}, fp8_enabled=False,
    )
    assert math.isnan(result)
    model.assert_not_called()
    model.train.assert_called_once()


def test_sft_cache_detects_same_size_source_edit_with_preserved_mtime(tmp_path):
    import os

    from data import SFTPackedBatcher

    path = tmp_path / "data.jsonl"
    path.write_text('{"prompt":"Q","response":"a"}\n', encoding="utf-8")
    before = path.stat()
    tokenizer = CharacterTokenizer()
    tokenizer.to_str = lambda: "character tokenizer"
    options = dict(pad_id=0, eos_id=1, val_records=0, max_records=None, seed=0)
    with patch("data.project_path", return_value=tmp_path / "cache"):
        first = SFTPackedBatcher(path, tokenizer, **options)
        path.write_text('{"prompt":"Q","response":"b"}\n', encoding="utf-8")
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        second = SFTPackedBatcher(path, tokenizer, **options)
    assert first.train_docs[0][0][-2] == ord("a")
    assert second.train_docs[0][0][-2] == ord("b")


def test_sft_replays_split_dialogue_context_and_counts_source_targets_once(tmp_path):
    import numpy as np

    import trainSFT
    from data import SFTPackedBatcher

    path = tmp_path / "data.jsonl"
    path.write_text('{"prompt":"Q","response":"a"}\n', encoding="utf-8")
    options = dict(pad_id=0, eos_id=1, val_records=0, max_records=None, seed=0, use_cache=False)
    batcher = SFTPackedBatcher(path, CharacterTokenizer(), **options)
    batcher.train_docs = [
        (np.array([1, 2, 3]), np.array([False, False, True])),
        (np.array([4, 5, 6, 7, 8]), np.array([False, False, True, True, True])),
    ]
    # Force a pack cut after the first supervised target in the second dialogue.
    batcher._order = np.array([0, 1])
    batcher._order_epoch = 0
    pack = dict(tokens_per_microbatch=4, max_seq_len=4)
    first = batcher.next_batch(**pack)
    assert first.targets.tolist() == [[-100, 3, -100, 6]]
    saved = trainSFT._snapshot_batcher_state(batcher)
    second = batcher.next_batch(**pack, max_source_tokens=2)
    assert second.input_ids.tolist() == [[4, 5, 6, 7]]
    assert second.targets.tolist() == [[-100, -100, 7, 8]]
    assert second.position_ids.tolist() == [[0, 1, 2, 3]]
    assert second.cu_seqlens.tolist() == [0, 4]
    assert second.valid_len == 4
    assert first.source_tokens + second.source_tokens == batcher.total_tokens == 6
    assert trainSFT.to_device(second, torch.device("cpu")).source_tokens == 2
    assert batcher.train_ptr == 2 and batcher.pending["train"] is None
    batcher.load_state_dict(saved)
    resumed = batcher.next_batch(**pack, max_source_tokens=2)
    torch.testing.assert_close(resumed.targets, second.targets)
    assert resumed.source_tokens == second.source_tokens


def test_dpo_cache_key_changes_with_reference_batching_and_tf32():
    _, _, original = run_dpo(reference_batch_size=2, tf32=True)
    _, _, batch_changed = run_dpo(reference_batch_size=4, tf32=True)
    _, _, tf32_changed = run_dpo(reference_batch_size=2, tf32=False)
    assert original != batch_changed
    assert original != tf32_changed
