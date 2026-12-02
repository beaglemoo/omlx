# SPDX-License-Identifier: Apache-2.0
"""Grammar token-history reads go through the model's expert-demand aware eval."""

from types import SimpleNamespace

import mlx.core as mx

from omlx.api.grammar import GrammarConstraintProcessor
from omlx.patches.mlx_lm_mtp import batch_generator as bg


class _Matcher:
    def __init__(self):
        self.accepted = []

    def is_terminated(self):
        return False

    def accept_token(self, token_id):
        self.accepted.append(token_id)
        return True

    def rollback(self, count):
        pass


def _processor():
    proc = GrammarConstraintProcessor.__new__(GrammarConstraintProcessor)
    proc._matcher = _Matcher()
    proc._terminated = False
    proc._base = None
    proc._committed = 0
    proc._speculative = []
    return proc


def test_proc_list_installs_model_eval_hook(monkeypatch):
    calls = []
    monkeypatch.setattr(
        bg, "_eval_for_model", lambda model, *arrays: calls.append((model, arrays))
    )
    model = object()
    proc = _processor()
    gen_batch = SimpleNamespace(logits_processors=[[proc]], model=model)

    assert bg._proc_list(gen_batch) == [proc]
    proc.sync(mx.array([1, 2], dtype=mx.int32))
    assert calls == []  # base position only, nothing to read
    proc.sync(mx.array([1, 2, 3, 4], dtype=mx.int32))

    assert proc._matcher.accepted == [3, 4]
    assert len(calls) == 1 and calls[0][0] is model


def test_proc_list_leaves_other_processors_alone():
    plain = SimpleNamespace()
    gen_batch = SimpleNamespace(logits_processors=[[plain]], model=object())
    assert bg._proc_list(gen_batch) == [plain]
    assert not hasattr(plain, "eval_history")


def test_sync_without_hook_still_reads_tokens():
    proc = _processor()
    proc._base = 1
    proc.sync(mx.array([9, 5, 6], dtype=mx.int32))
    assert proc._matcher.accepted == [5, 6]
