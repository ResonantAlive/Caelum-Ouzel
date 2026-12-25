from __future__ import annotations

import copy
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock, patch

import build_pretrain_ids

from data import PretrainPackedBatcher
from test_data_formats import _close_corpora, _write_corpus
from train import _initialize_pretrain_corpora
from training_utils import iter_jsonl


class CorpusTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = self.root / "manifest.yaml"
        self.manifest.write_text(
            "val_docs_per_corpus: 1\ncorpora:\n  - {name: base, path: base}\n",
            encoding="utf-8",
        )
        _write_corpus(self.root, "base", [5] * 24)

    def batcher(self, shuffle: int = 0) -> PretrainPackedBatcher:
        batcher = PretrainPackedBatcher(
            self.manifest, vocab_size=1000, pad_id=0, seed=7,
            document_shuffle_buffer=shuffle,
        )
        self.addCleanup(_close_corpora, batcher.corpora)
        return batcher

    def test_manifest_rejects_alias_of_same_corpus(self) -> None:
        with self.manifest.open("a", encoding="utf-8") as f:
            f.write("  - {name: alias, path: ./base}\n")
        with self.assertRaisesRegex(ValueError, "duplicate.*path"):
            self.batcher()

    def test_shuffle_disabled_checkpoint_cannot_enable_shuffling(self) -> None:
        first = self.batcher()
        first.next_batch(tokens_per_microbatch=12, max_seq_len=8)
        state = first.state_dict()
        with self.assertRaisesRegex(ValueError, "shuffle buffer"):
            self.batcher(shuffle=8).load_state_dict(state)

    def test_late_corpus_ignores_exhausted_queues_and_counts_real_tokens(self) -> None:
        _write_corpus(self.root, "small", [5] * 2)
        _write_corpus(self.root, "late", [5] * 24)
        batcher = self.batcher()
        batcher.add_corpora([{"path": "small"}])
        batcher.next_batch(tokens_per_microbatch=60, max_seq_len=8)
        self.assertEqual(batcher.source_prediction_tokens, {"base": 56, "small": 4})
        batcher.add_corpora([{"path": "late"}])
        batcher.next_batch(tokens_per_microbatch=32, max_seq_len=8)
        self.assertEqual(
            batcher.source_prediction_tokens, {"base": 72, "small": 4, "late": 16}
        )
        restored = self.batcher()
        restored.load_state_dict(batcher.state_dict())
        self.assertEqual(restored.source_prediction_tokens, batcher.source_prediction_tokens)
        for stream in (batcher, restored):
            stream.next_batch(tokens_per_microbatch=8, max_seq_len=8)
            self.assertEqual(stream.source_prediction_tokens["late"], 20)


    def test_empty_source_preserves_existing_shards(self) -> None:
        source = self.root / "empty.jsonl"
        source.touch()
        output = self.root / "base"
        original = {file.name: file.read_bytes() for file in output.iterdir()}
        for fresh in (False, True):
            args = Namespace(
                config=None, tokenizer=source, input=source, output=output,
                workers=1, fresh=fresh, exclude=[], chunk_mb=1,
            )
            tokenizer = Mock(get_vocab_size=Mock(return_value=1000))
            with (
                patch.object(build_pretrain_ids, "parse_args", return_value=args),
                patch.object(build_pretrain_ids, "load_yaml", return_value={}),
                patch.object(build_pretrain_ids, "load_tokenizer", return_value=tokenizer),
                patch.object(build_pretrain_ids, "token_id", return_value=1),
                self.assertRaisesRegex(SystemExit, "no nonempty input tasks"),
            ):
                build_pretrain_ids.main()
            self.assertEqual(
                {file.name: file.read_bytes() for file in output.iterdir()}, original
            )

    def test_jsonl_encoding_preserves_non_ascii_records(self) -> None:
        records = [{"text": "a" * 65536}, {"text": "\u4e2d\u6587"}, {"text": "\U0001f680"}]
        document = "\r\n".join(json.dumps(record, ensure_ascii=False) for record in records)
        for encoding in (
            "gb18030", "utf-8-sig", "utf-16", "utf-16-be", "utf-32", "utf-32-le",
        ):
            with self.subTest(encoding=encoding):
                source = self.root / f"{encoding}.jsonl"
                source.write_bytes(document.encode(encoding))
                self.assertEqual(list(iter_jsonl(source)), records)
                tasks = build_pretrain_ids._build_tasks([source], 32768)
                decoded = [
                    record for task in tasks for record in build_pretrain_ids._iter_jsonl_task(task)
                ]
                self.assertEqual(decoded, records)


    def test_resume_rejects_rebuilt_dynamic_corpus(self) -> None:
        late = _write_corpus(self.root, "late", [5] * 24)
        first = self.batcher()
        first.add_corpora([{"path": "late"}])
        state = first.state_dict()

        metadata_file = late / "corpus.json"
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        metadata["build_fingerprint"] = "different-fingerprint"
        metadata_file.write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "corpus build identity changed"):
            self.batcher().load_state_dict(state)

        # Checkpoints written before dynamic identities remain loadable.
        state["corpus_entries"][-1].pop("build_identity")
        self.batcher().load_state_dict(state)


    def test_startup_restores_checkpoint_order_before_new_discovery(self) -> None:
        train, evaluation = self.batcher(), self.batcher()
        options = {"pattern": "auto-*", "weight": 1.0, "val_docs": 3}
        for name in ("auto-z", "auto-m"):
            _write_corpus(self.root, name, [4, 7, 5, 9] * 10)
            _initialize_pretrain_corpora(
                train, evaluation, checkpoint_extra={}, discovery_root=self.root, **options
            )
            train.next_batch(tokens_per_microbatch=20, max_seq_len=8)
            evaluation.next_batch(tokens_per_microbatch=20, max_seq_len=8, split="val")

        checkpoint = copy.deepcopy({
            "batcher": train.state_dict(), "eval_batcher": evaluation.state_dict()
        })
        new_path = _write_corpus(self.root, "auto-a", [2, 6, 7] * 12)
        _initialize_pretrain_corpora(
            train, evaluation, checkpoint_extra={}, discovery_root=self.root, **options
        )
        restored, restored_eval = self.batcher(), self.batcher()
        _initialize_pretrain_corpora(
            restored, restored_eval, checkpoint_extra=checkpoint,
            discovery_root=self.root, **options,
        )

        for first, second, split in (
            (train, restored, "train"), (evaluation, restored_eval, "val")
        ):
            self.assertEqual(
                [Path(entry["path"]).name for entry in second.corpus_entries],
                ["base", "auto-z", "auto-m", "auto-a"],
            )
            self.assertEqual(second._mix_prediction_tokens, first._mix_prediction_tokens)
            new_name = next(corpus.name for corpus in second.corpora if corpus.path == new_path)
            self.assertGreater(second._mix_prediction_tokens[split][new_name], 0)
            expected = first.next_batch(tokens_per_microbatch=32, max_seq_len=8, split=split)
            actual = second.next_batch(tokens_per_microbatch=32, max_seq_len=8, split=split)
            self.assertEqual(actual.input_ids.tolist(), expected.input_ids.tolist())
            self.assertEqual(actual.targets.tolist(), expected.targets.tolist())
