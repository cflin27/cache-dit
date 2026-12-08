from types import SimpleNamespace

import pytest
import torch
from diffusers.models.modeling_utils import ModelMixin

from cache_dit import caching
from cache_dit.attention import set_attn_backend
from cache_dit.attention.backends.register import _AttnBackend


class _DummyDiffusersModule(ModelMixin):

  def __init__(self):
    super().__init__()
    self.backends: list[str] = []

  def set_attention_backend(self, backend: str) -> None:
    self.backends.append(backend)


class _DummyProcessor(torch.nn.Module):

  def __init__(self):
    super().__init__()


class _DummyAttentionModule(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.processor = _DummyProcessor()
    self._attention_backend = None


class _DummyNonDiffusersTransformer(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.attn = _DummyAttentionModule()


def test_set_attn_backend_is_not_reexported_from_caching_module():
  assert not hasattr(caching, "set_attn_backend")


def test_set_attn_backend_uses_diffusers_api_when_available():
  module = _DummyDiffusersModule()

  set_attn_backend(module, _AttnBackend.NATIVE.value)

  assert module.backends == [_AttnBackend.NATIVE.value]


@pytest.mark.parametrize("primary", ["present", "absent", "shared"])
def test_set_attn_backend_applies_to_both_denoising_transformers(primary):
  secondary = _DummyDiffusersModule()
  transformer = secondary if primary == "shared" else _DummyDiffusersModule()
  pipe = SimpleNamespace(
    transformer=transformer if primary != "absent" else None,
    transformer_2=secondary,
  )

  set_attn_backend(pipe, _AttnBackend.NATIVE.value)

  assert secondary.backends == [_AttnBackend.NATIVE.value]
  assert transformer.backends == ([] if primary == "absent" else [_AttnBackend.NATIVE.value])


def test_set_attn_backend_is_noop_when_backend_is_none():
  module = _DummyDiffusersModule()

  set_attn_backend(module, None)

  assert module.backends == []


def test_set_attn_backend_keeps_diffusers_only_backend_strings():
  module = _DummyDiffusersModule()

  set_attn_backend(module, "flash")

  assert module.backends == ["flash"]


def test_set_attn_backend_falls_back_to_local_attention_backend_attr():
  module = _DummyNonDiffusersTransformer()

  set_attn_backend(module, _AttnBackend.NATIVE.value)

  assert module.attn._attention_backend == _AttnBackend.NATIVE.value
  assert module.attn.processor._attention_backend == _AttnBackend.NATIVE.value


def test_set_attn_backend_accepts_cache_dit_flash_backend_for_local_modules():
  module = _DummyNonDiffusersTransformer()

  set_attn_backend(module, _AttnBackend.FLASH.value)

  assert module.attn._attention_backend == _AttnBackend.FLASH.value
  assert module.attn.processor._attention_backend == _AttnBackend.FLASH.value
