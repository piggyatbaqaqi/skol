"""Tests for mistral_transfer_learning.py.

Only ``load_base_model``'s call into transformers is covered: transformers
5 removed ``use_auth_token`` from ``from_pretrained`` in favour of
``token``.
"""
from __future__ import annotations

from typing import Any, Dict
from unittest import mock

import pytest

import mistral_transfer_learning as mtl


def load(**kwargs: Any) -> Dict[str, Any]:
    with mock.patch.object(mtl, 'AutoModelForCausalLM') as model_cls:
        mtl.load_base_model('example/model', bnb_config=mock.Mock(),
                            **kwargs)
    return dict(model_cls.from_pretrained.call_args.kwargs)


@pytest.mark.xfail(strict=True, reason='still passes use_auth_token')
def test_load_base_model_passes_token() -> None:
    assert load(use_auth_token=True)['token'] is True


@pytest.mark.xfail(strict=True, reason='still passes use_auth_token')
def test_load_base_model_does_not_pass_use_auth_token() -> None:
    assert 'use_auth_token' not in load()


def test_load_base_model_returns_the_loaded_model() -> None:
    with mock.patch.object(mtl, 'AutoModelForCausalLM') as model_cls:
        model = mtl.load_base_model('example/model', bnb_config=mock.Mock())
    assert model is model_cls.from_pretrained.return_value
