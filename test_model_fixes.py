"""Regression tests for training shapes, checkpoint compatibility and inference."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from data import PackedBatch
from model import GPT, ModelConfig
from training_utils import load_model_weights, preallocate_cudagraph_grads


def tiny_model(**overrides):
    settings = dict(
        vocab_size=64, block_size=32, n_layer=1, n_head=2, n_kv_head=1,
        n_embd=32, n_expert=2, expert_hidden_size=32, shared_expert_hidden_size=16,
        use_transformer_engine=False, require_flash_attn_for_packing=False,
        gradient_checkpointing=False, linear_cross_entropy_backend="standard",
    )
    return GPT(ModelConfig(**{**settings, **overrides}))


class PackedFP8Tests(unittest.TestCase):
    def test_partial_sft_batch_preserves_real_tokens_and_loss(self):
        batch = PackedBatch(
            input_ids=torch.arange(13)[None],
            targets=torch.arange(1, 14)[None],
            position_ids=torch.arange(13)[None],
            cu_seqlens=torch.tensor([0, 13], dtype=torch.int32),
            max_seqlen=13, valid_len=13,
            loss_mask=torch.arange(13)[None] > 3,
        )
        padded = batch.pad_for_fp8(pad_id=7)
        self.assertEqual(padded.input_ids.shape, (1, 16))
        self.assertEqual(padded.valid_len, 13)
        self.assertEqual(padded.cu_seqlens.tolist(), [0, 13])
        self.assertEqual(padded.input_ids[0, 13:].tolist(), [7] * 3)
        self.assertEqual(padded.targets[0, 13:].tolist(), [-100] * 3)
        self.assertFalse(padded.loss_mask[0, 13:].any())
        self.assertIs(padded.pad_for_fp8(pad_id=7), padded)
        model = tiny_model(block_size=13)

        def forward(item):
            return model(
                item.input_ids, item.targets, position_ids=item.position_ids,
                cu_seqlens=item.cu_seqlens, max_seqlen=item.max_seqlen,
                valid_len=item.valid_len, loss_mask=item.loss_mask,
                sparse_loss=True, return_logits=False,
            )

        output = forward(batch)
        actual = forward(padded)
        torch.testing.assert_close(actual.loss, output.loss)


class CrossEntropyBackendTests(unittest.TestCase):
    def test_missing_liger_allows_cpu_and_sparse_loss(self):
        with patch("model.LigerFusedLinearCrossEntropyLoss", None):
            model = tiny_model(linear_cross_entropy_backend="liger")
        x = torch.tensor([[1, 2, 3]])
        y = torch.tensor([[-100, 3, 4]])
        dense = model(x, y, return_logits=False)
        sparse = model(x, y, return_logits=False, sparse_loss=True)
        torch.testing.assert_close(dense.loss, sparse.loss)
        dense.loss.backward()


class RouterPrecisionTests(unittest.TestCase):
    def test_config_controls_gemm_when_model_weights_use_another_dtype(self):
        for precision, model_dtype, gemm_dtype in (
            ("float32", torch.bfloat16, torch.float32),
            ("bfloat16", torch.float64, torch.bfloat16),
        ):
            with self.subTest(precision=precision):
                model = tiny_model(router_gemm_precision=precision).to(model_dtype)
                moe = model.blocks[0].moe
                x = torch.randn(1, 3, model.config.n_embd, dtype=model_dtype)
                with patch("model.F.linear", wraps=torch.nn.functional.linear) as linear:
                    _, aux, z, _ = moe(x)
                (router_call,) = [call for call in linear.call_args_list
                                  if call.args[1].shape == moe.router.weight.shape]
                self.assertEqual([operand.dtype for operand in router_call.args[:2]],
                                 [gemm_dtype] * 2)
                self.assertEqual(aux.dtype, torch.float32)
                self.assertEqual(z.dtype, torch.float32)


class GenerationTests(unittest.TestCase):
    def test_rows_finish_at_different_steps(self):
        model = tiny_model().eval()
        tokens = torch.tensor([[3, 4], [5, 3]])
        outputs = [SimpleNamespace(logits=torch.nn.functional.one_hot(
            step[:, None], num_classes=64).float()) for step in tokens]
        with patch.object(model, "forward", side_effect=outputs) as forward:
            result = model.generate(torch.tensor([[1], [2]]), 8,
                                    temperature=0, eos_token_id=3)
        self.assertEqual(result.tolist(), [[1, 3, 3], [2, 4, 3]])
        self.assertEqual(forward.call_count, 2)


class StableGradientTests(unittest.TestCase):
    def test_native_dispatch_rejects_stable_gradients_before_allocating_them(self):
        model = tiny_model()
        with self.assertRaisesRegex(ValueError, "incompatible with native MoE"):
            preallocate_cudagraph_grads(model)
        self.assertTrue(all(p.grad is None for p in model.parameters()))


class InitializationTests(unittest.TestCase):
    def test_validates_checkpoint_provenance_and_accepts_runtime_changes(self):
        source = tiny_model()
        target = tiny_model(block_size=64, gradient_checkpointing=True)
        different_rope = tiny_model(rope_theta=100.0)
        metadata = (
            {"run_identity": {"details": {"tokenizer_sha256": "expected"}}},
            {"dpo_run_identity": {"tokenizer": {"sha256": "expected"}}},
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "init.pt"
            for extra in metadata:
                torch.save({"model": source.state_dict(),
                            "model_config": source.config.to_dict(), "extra": extra}, path)
                load_model_weights(target, path, tokenizer_sha256="expected")
                with self.assertRaisesRegex(ValueError, "tokenizer SHA-256 mismatch"):
                    load_model_weights(target, path, tokenizer_sha256="wrong")
                with self.assertRaisesRegex(ValueError, "model config mismatch: rope_theta"):
                    load_model_weights(different_rope, path, tokenizer_sha256="expected")

    def test_raw_weights_warn_and_cannot_silently_overwrite_tied_weight(self):
        model = tiny_model()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.pt"
            state = model.state_dict()
            torch.save(state, path)
            with self.assertWarnsRegex(UserWarning, "lacks this metadata"):
                load_model_weights(model, path, tokenizer_sha256="expected")
            state["lm_head.weight"] = state["lm_head.weight"] + 1
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, "different embedding and LM head"):
                load_model_weights(model, path, tokenizer_sha256="expected")


class DPOAlignmentTests(unittest.TestCase):
    def test_equal_length_pair_aligns_flattened_rows_for_fp8(self):
        from trainDPO import collate

        pair = (([1] * 13, [2] * 13), ([1] * 13, [3] * 13))
        x, y, mask, full, supervised, cu, longest = collate(
            [pair], [0], 0, torch.device("cpu")
        )
        self.assertEqual(x.numel() % 8, 0)
        self.assertEqual(mask.sum().item(), 26)
        self.assertEqual(supervised, 26)
        self.assertFalse(full)
        self.assertEqual(longest, 13)
        self.assertEqual(cu.tolist(), [0, 13, 26])
        self.assertTrue(y[~mask].eq(-100).all())

    def test_padding_outside_context_uses_real_positions(self):
        from trainDPO import collate

        model = tiny_model(block_size=13).eval()
        pair = (([1] * 13, [2] * 13), ([1] * 10, [3] * 10))
        x, y, mask, _, _, cu, longest = collate([pair], [0], 0, torch.device("cpu"))
        self.assertGreater(x.size(1), model.config.block_size)
        padded = model(x, targets=y, attention_mask=mask,
                       padded_cu_seqlens=cu, padded_max_seqlen=longest)
        for row, (ids, _) in enumerate(pair):
            ref = model(torch.tensor([ids]))
            torch.testing.assert_close(padded.logits[row, :len(ids)], ref.logits[0])
        with self.assertRaisesRegex(ValueError, "exceeds block_size"):
            model(x, attention_mask=mask, padded_max_seqlen=14, padded_cu_seqlens=cu)
