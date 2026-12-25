from unittest.mock import patch

import pytest

import training_utils as utils
from test_performance_paths import LinearCrossEntropyTests


def test_failed_checkpoint_preserves_last_symlink_target(tmp_path):
    previous = tmp_path / "step_1.pt"
    previous.write_bytes(b"previous checkpoint")
    last = tmp_path / "last.pt"
    try:
        last.symlink_to(previous.name)
    except OSError:
        pytest.skip("this filesystem or account cannot create symlinks")
    model = LinearCrossEntropyTests()._model()
    with (
        patch.object(utils, "atomic_torch_save", side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        utils.save_checkpoint(
            tmp_path, model=model, optimizer=None, step=2, tokens_seen=0,
            extra=None, keep_last=1,
        )
    assert last.read_bytes() == b"previous checkpoint"


def test_new_last_checkpoint_is_retained_after_saving_from_old_step(tmp_path):
    (tmp_path / "step_20.pt").touch()
    (tmp_path / "step_30.pt").touch()
    path = utils.save_checkpoint(
        tmp_path, model=LinearCrossEntropyTests()._model(), optimizer=None,
        step=4, tokens_seen=0, extra=None, keep_last=2,
    )
    assert sorted(p.name for p in tmp_path.glob("step_*.pt")) == ["step_30.pt", "step_4.pt"]
    assert (tmp_path / "last.pt").read_bytes() == path.read_bytes()
