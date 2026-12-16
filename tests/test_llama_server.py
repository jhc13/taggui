"""
The llama-server captioning backend
(`auto_captioning/llama_server_captioning_model.py`) and the llama model
classes (Qwen4, Gemma 4, Qwen 3.8 — all server-based): the
server-argument builder, the response/thinking split, the
second-shard layout, the server-binary resolution (configured / managed /
PATH), the build-number check, the API key and auth headers, the output
pump, the Windows kill-on-close job constants and struct layout (the
Windows calls themselves are best-effort and unverified — see the Phase 6
checklist), the models-directory default, the model-instance wiring
(thinking control and request fields, settings updates, local-file
resolution, the shard-hook pair validation, cleanup, the vision-ubatch
start-up wiring with the launch stubbed) and the request error paths. The
download path is covered with a stubbed
`snapshot_download` (no network, no `huggingface_hub` download). No
server is started and no model is loaded — the lifecycle is covered by
its pure helpers; the worker protocol
around it is covered by `test_subprocess_manager.py` and
`test_model_worker.py`. The module never imports `llama_cpp`, and its one
heavy dependency (`huggingface_hub`, download path only) is imported
lazily — `test_import_isolation.py` checks that in a clean subprocess.
"""
import ctypes
import io
import json
import multiprocessing as mp
import os
import stat
import struct
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from auto_captioning import llama_server_captioning_model as server_module
from auto_captioning.llama_server_captioning_model import (
    LlamaServerCaptioningModel, build_server_args, check_server_build,
    ensure_second_shard, find_free_port, get_default_models_directory,
    mask_api_key, resolve_server_binary, split_server_response)
from auto_captioning.llama_settings import (DEFAULT_LLAMA_SETTINGS,
                                            QWEN_THINKING_END_TOKEN)
from auto_captioning.models.gemma_4 import Gemma4
from auto_captioning.models.qwen_3_8 import Qwen38
from auto_captioning.models.qwen_4 import Qwen4
from auto_captioning.settings_group import (LLAMA_GROUPS, QWEN38_GROUPS,
                                            QWEN4_GROUPS)
from auto_captioning.worker_context import WorkerContext

QWEN4_ID = 'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO'
GEMMA4_ID = 'llmfan46/gemma-4-31B-it-uncensored-heretic'
QWEN38_ID = 'HauhauCS/Qwen3.8-27B-Uncensored'

# The thinking-block end tokens, built from parts so no file contains the
# raw markers (the same convention as `test_llama_settings.py`).
END_TOKEN = '<' + '/think' + '>'
GEMMA_END_TOKEN = '<channel' + '|>'


def _caption_settings(**overrides):
    settings = {
        'model_id': QWEN4_ID,
        'prompt': '',
        'remove_tag_separators': False,
        'seed': 0,
        'generation_parameters': {
            'max_new_tokens': 2048,
            'temperature': 1.0,
            'top_k': 20,
            'top_p': 0.95,
            'repetition_penalty': 1.0,
        },
    }
    settings.update(overrides)
    return settings


def _make_model(models_directory_path=None, model_class=Qwen4, **overrides):
    context = WorkerContext(models_directory_path, ', ', mp.Event())
    return model_class(worker_context=context,
                       caption_settings=_caption_settings(**overrides))


class _NgramWithoutShardName(Qwen4):
    """A model overriding only one of the two shard hooks — the pair must
    be set together (see `LlamaServerCaptioningModel._shard_file_names`)."""

    @staticmethod
    def get_second_shard_file_name() -> str | None:
        return None


class _ShardNameWithoutNgram(Qwen4):
    """The other half of the pair mismatch."""

    @staticmethod
    def get_ngram_file_name() -> str | None:
        return None


class _NonCausalWithoutBudget(LlamaServerCaptioningModel):
    """A non-causal-vision model that declares no budget attribute — the
    ubatch resolution must fall back to None (no flag), not raise (the
    budget attributes are resolved with `getattr`; the base declares
    none)."""

    non_causal_vision = True


def _flag_value(args: list[str], flag: str) -> str:
    """The value that follows `flag` in an argument list."""
    index = args.index(flag)
    return args[index + 1]


# --- build_server_args ------------------------------------------------------------


class TestBuildServerArgs:

    def test_the_defaults_map_to_the_expected_flags(self):
        args = build_server_args('/models/model.gguf', '/models/mmproj.gguf',
                                 1234, {}, 1024, 4096)
        assert args[:2] == ['--model', '/models/model.gguf']
        assert _flag_value(args, '--mmproj') == '/models/mmproj.gguf'
        assert _flag_value(args, '--host') == '127.0.0.1'
        assert _flag_value(args, '--port') == '1234'
        assert '--jinja' in args
        # The unset GPU-layers setting is the −1 "All" value, which the
        # server takes as `all`.
        assert _flag_value(args, '--gpu-layers') == 'all'
        assert _flag_value(args, '--ctx-size') == str(
            DEFAULT_LLAMA_SETTINGS['n_ctx'])
        # The KV cache names are the ggml type names, lowercased; the
        # default is Q8_0.
        assert _flag_value(args, '--cache-type-k') == 'q8_0'
        assert _flag_value(args, '--cache-type-v') == 'q8_0'
        # The quantized KV cache types require flash attention.
        assert _flag_value(args, '--flash-attn') == 'on'
        assert _flag_value(args, '--image-min-tokens') == '1024'
        assert _flag_value(args, '--image-max-tokens') == '4096'

    def test_a_none_image_budget_omits_the_flags(self):
        # A model without a budget passes None for both: no flags, so the
        # server reads the mmproj metadata defaults (the old in-process
        # backend's behavior).
        args = build_server_args('/m.gguf', '/mmproj.gguf', 1, {}, None, None)
        assert '--image-min-tokens' not in args
        assert '--image-max-tokens' not in args

    def test_a_max_only_budget_passes_only_the_max_flag(self):
        # The shipped shape: the Qwen models set only the ceiling (the min
        # stays at the server default), so only --image-max-tokens is passed.
        args = build_server_args('/m.gguf', '/mmproj.gguf', 1, {}, None, 4096)
        assert _flag_value(args, '--image-max-tokens') == '4096'
        assert '--image-min-tokens' not in args

    def test_vision_ubatch_is_passed_when_set(self):
        # A non-causal-vision model (Gemma 4) raises the ubatch to the image
        # budget so the server does not cap it to the default n_ubatch.
        args = build_server_args('/m.gguf', '/mmproj.gguf', 1, {}, None, 560,
                                 vision_ubatch=560)
        assert _flag_value(args, '--image-max-tokens') == '560'
        assert _flag_value(args, '--ubatch-size') == '560'

    def test_vision_ubatch_is_omitted_by_default(self):
        # Causal-vision models (Qwen) pass no ubatch override.
        args = build_server_args('/m.gguf', '/mmproj.gguf', 1, {}, None, 4096)
        assert '--ubatch-size' not in args

    def test_an_explicit_layer_count_is_passed_through(self):
        args = build_server_args('/m.gguf', None, 1,
                                 {'n_gpu_layers': 12}, 1024, 4096)
        assert _flag_value(args, '--gpu-layers') == '12'
        assert _flag_value(args, '--gpu-layers') != 'all'
        # Zero layers (the model stays on the CPU) is passed as `0`.
        args = build_server_args('/m.gguf', None, 1,
                                 {'n_gpu_layers': 0}, 1024, 4096)
        assert _flag_value(args, '--gpu-layers') == '0'

    def test_without_a_vision_file_no_mmproj_flag_is_added(self):
        args = build_server_args('/m.gguf', None, 1, {}, 1024, 4096)
        assert '--mmproj' not in args

    def test_the_kv_cache_type_is_lowercased(self):
        args = build_server_args('/m.gguf', None, 1,
                                 {'kv_cache_type': 'Q4_0'}, 1024, 4096)
        assert _flag_value(args, '--cache-type-k') == 'q4_0'
        assert _flag_value(args, '--cache-type-v') == 'q4_0'

    def test_an_unknown_kv_cache_type_falls_back_to_the_default(self):
        args = build_server_args('/m.gguf', None, 1,
                                 {'kv_cache_type': 'Q1_K'}, 1024, 4096)
        assert _flag_value(args, '--cache-type-k') == \
            DEFAULT_LLAMA_SETTINGS['kv_cache_type'].lower()

    def test_the_context_size_is_passed_through(self):
        args = build_server_args('/m.gguf', None, 1, {'n_ctx': 8192},
                                 1024, 4096)
        assert _flag_value(args, '--ctx-size') == '8192'

    def test_a_missing_context_size_uses_the_default(self):
        # `get_llama_settings` always fills the defaults in production;
        # the builder's own fallback covers a bare settings dict.
        args = build_server_args('/m.gguf', None, 1, {}, 1024, 4096)
        assert _flag_value(args, '--ctx-size') == str(
            DEFAULT_LLAMA_SETTINGS['n_ctx'])

    def test_the_thinking_settings_are_not_server_flags(self):
        # They are per-request `chat_template_kwargs` (see
        # `get_template_variables`), so changing them does not restart
        # the server; the load-time argument list must not contain them.
        args = build_server_args('/m.gguf', None, 1,
                                 {'enable_thinking': True,
                                  'reasoning_effort': 'high'}, 1024, 4096)
        joined = ' '.join(args)
        assert '--reasoning-effort' not in args
        assert 'thinking' not in joined.lower()

    def test_no_api_key_flag_without_a_key(self):
        # The default (no key) and an empty key both omit the flag.
        assert '--api-key' not in build_server_args(
            '/m.gguf', None, 1, {}, 1024, 4096)
        assert '--api-key' not in build_server_args(
            '/m.gguf', None, 1, {}, 1024, 4096, api_key='')

    def test_the_api_key_is_passed_as_a_flag(self):
        # The flag is verified against the pinned build's `--help`
        # (`--api-key KEY`).
        args = build_server_args('/m.gguf', None, 1, {}, 1024, 4096,
                                 api_key='secret')
        assert _flag_value(args, '--api-key') == 'secret'


class TestMaskApiKey:

    def test_the_key_value_is_replaced(self):
        args = ['--model', 'm', '--api-key', 'secret', '--port', '1']
        assert mask_api_key(args) == ['--model', 'm', '--api-key', '****',
                                      '--port', '1']

    def test_without_the_flag_the_args_are_unchanged(self):
        args = ['--model', 'm', '--port', '1']
        assert mask_api_key(args) == args

    def test_a_trailing_flag_without_a_value_does_not_crash(self):
        assert mask_api_key(['--api-key']) == ['--api-key']


# --- split_server_response ---------------------------------------------------------


def _response(content, reasoning=None):
    message = {'content': content}
    if reasoning is not None:
        message['reasoning_content'] = reasoning
    return {'choices': [{'message': message}]}


class TestSplitServerResponse:

    def test_the_server_extracted_reasoning_is_used_directly(self):
        response = _response('A cat sitting on a mat.',
                             reasoning='Let me look at the image.')
        assert split_server_response(response, END_TOKEN, True) == \
            ('Let me look at the image.', 'A cat sitting on a mat.', '')

    def test_without_server_reasoning_the_block_is_split_at_the_token(self):
        raw = ('Let me look at the image.' + END_TOKEN
               + ' A cat sitting on a mat.')
        assert split_server_response(_response(raw), END_TOKEN, True) == \
            ('Let me look at the image.', 'A cat sitting on a mat.', '')

    def test_an_empty_caption_with_thinking_on_is_flagged_as_cut_off(self):
        raw = 'A long thought' + END_TOKEN
        thinking, caption, note = split_server_response(
            _response(raw), END_TOKEN, True)
        assert (thinking, caption) == ('A long thought', '')
        assert 'cut off' in note

    def test_an_unclosed_block_with_thinking_on_is_flagged(self):
        raw = 'The model ran out of tokens mid-thought.'
        thinking, caption, note = split_server_response(
            _response(raw), END_TOKEN, True)
        assert (thinking, caption) == ('', raw)
        assert 'never closed' in note

    def test_thinking_off_produces_no_notes(self):
        assert split_server_response(_response('A cat.'), END_TOKEN,
                                     False) == ('', 'A cat.', '')
        # Even an empty completion is not flagged with thinking off.
        assert split_server_response(_response(''), END_TOKEN, False) == \
            ('', '', '')

    def test_a_model_without_a_thinking_block_produces_no_notes(self):
        assert split_server_response(_response('A cat.'), None, True) == \
            ('', 'A cat.', '')

    def test_a_missing_message_is_an_empty_completion(self):
        response = {'choices': [{'message': None}]}
        thinking, caption, note = split_server_response(response, END_TOKEN,
                                                        True)
        assert (thinking, caption) == ('', '')
        assert 'cut off' in note

    def test_the_text_is_stripped(self):
        assert split_server_response(_response('  A cat.  '), END_TOKEN,
                                     False) == ('', 'A cat.', '')


# --- ensure_second_shard ------------------------------------------------------------


class TestEnsureSecondShard:

    def test_the_ngram_table_is_linked_as_the_second_shard(self, tmp_path):
        model_path = tmp_path / 'model-00001-of-00002.gguf'
        model_path.write_bytes(b'model')
        ngram_path = tmp_path / 'ngram' / 'table.gguf'
        ngram_path.parent.mkdir()
        ngram_path.write_bytes(b'table')
        target = ensure_second_shard(model_path, ngram_path,
                                     'model-00002-of-00002.gguf')
        assert target == tmp_path / 'model-00002-of-00002.gguf'
        assert target.is_symlink()
        assert target.resolve() == ngram_path.resolve()
        # The link serves the table's content.
        assert target.read_bytes() == b'table'

    def test_an_existing_file_at_the_target_is_left_alone(self, tmp_path):
        model_path = tmp_path / 'model-00001-of-00002.gguf'
        model_path.write_bytes(b'model')
        ngram_path = tmp_path / 'table.gguf'
        ngram_path.write_bytes(b'table')
        target = tmp_path / 'model-00002-of-00002.gguf'
        target.write_bytes(b'already there')
        assert ensure_second_shard(model_path, ngram_path,
                                   'model-00002-of-00002.gguf') == target
        assert not target.is_symlink()
        assert target.read_bytes() == b'already there'

    def test_a_broken_symlink_is_replaced(self, tmp_path):
        model_path = tmp_path / 'model-00001-of-00002.gguf'
        model_path.write_bytes(b'model')
        ngram_path = tmp_path / 'table.gguf'
        ngram_path.write_bytes(b'table')
        target = tmp_path / 'model-00002-of-00002.gguf'
        target.symlink_to(tmp_path / 'gone.gguf')
        ensure_second_shard(model_path, ngram_path,
                            'model-00002-of-00002.gguf')
        assert target.resolve() == ngram_path.resolve()
        assert target.read_bytes() == b'table'

    def test_a_symlink_to_the_wanted_table_is_left_alone(self, tmp_path):
        # Idempotent: the link already serves the wanted table.
        model_path = tmp_path / 'model-00001-of-00002.gguf'
        model_path.write_bytes(b'model')
        ngram_path = tmp_path / 'ngram' / 'table.gguf'
        ngram_path.parent.mkdir()
        ngram_path.write_bytes(b'table')
        target = tmp_path / 'model-00002-of-00002.gguf'
        target.symlink_to(ngram_path)
        assert ensure_second_shard(model_path, ngram_path,
                                   'model-00002-of-00002.gguf') == target
        assert target.is_symlink()

    def test_a_symlink_to_a_different_table_is_replaced(self, tmp_path):
        # The size choice changed after a first download: the old table's
        # link is replaced by the new one's (a real file is never touched —
        # see `test_an_existing_file_at_the_target_is_left_alone`).
        model_path = tmp_path / 'model-00001-of-00002.gguf'
        model_path.write_bytes(b'model')
        old_table = tmp_path / 'ngram' / 'old.gguf'
        old_table.parent.mkdir()
        old_table.write_bytes(b'old')
        new_table = tmp_path / 'ngram' / 'new.gguf'
        new_table.write_bytes(b'new')
        target = tmp_path / 'model-00002-of-00002.gguf'
        target.symlink_to(old_table)
        assert ensure_second_shard(model_path, new_table,
                                   'model-00002-of-00002.gguf') == target
        assert target.resolve() == new_table.resolve()
        assert target.read_bytes() == b'new'

    def test_a_hard_link_to_the_current_table_is_kept(self, tmp_path):
        # The Windows fallback (no symlink privilege) made this link on an
        # earlier run: it already serves the wanted table, so it is left
        # alone like an idempotent symlink.
        model_path = tmp_path / 'model-00001-of-00002.gguf'
        model_path.write_bytes(b'model')
        ngram_path = tmp_path / 'ngram' / 'table.gguf'
        ngram_path.parent.mkdir()
        ngram_path.write_bytes(b'table')
        target = tmp_path / 'model-00002-of-00002.gguf'
        os.link(ngram_path, target)
        assert ensure_second_shard(model_path, ngram_path,
                                   'model-00002-of-00002.gguf') == target
        assert os.path.samefile(target, ngram_path)
        assert target.read_bytes() == b'table'

    def test_a_hard_link_to_an_older_table_is_replaced(self, tmp_path):
        # The size choice changed after a first download (the Windows
        # fallback had linked the old table): the link is replaced — the
        # old table file keeps its own link, so nothing is lost.
        model_path = tmp_path / 'model-00001-of-00002.gguf'
        model_path.write_bytes(b'model')
        old_table = tmp_path / 'ngram' / 'old.gguf'
        old_table.parent.mkdir()
        old_table.write_bytes(b'old')
        new_table = tmp_path / 'ngram' / 'new.gguf'
        new_table.write_bytes(b'new')
        target = tmp_path / 'model-00002-of-00002.gguf'
        os.link(old_table, target)
        assert ensure_second_shard(model_path, new_table,
                                   'model-00002-of-00002.gguf') == target
        assert os.path.samefile(target, new_table)
        assert target.read_bytes() == b'new'
        assert old_table.is_file()

    def test_the_link_falls_back_to_a_hard_link_when_symlinks_are_denied(
            self, tmp_path, monkeypatch):
        # Windows without Developer Mode: creating the symlink raises
        # (WinError 1314) after the download has completed — the hard link
        # takes its place: no privilege needed, no extra disk.
        model_path = tmp_path / 'model-00001-of-00002.gguf'
        model_path.write_bytes(b'model')
        ngram_path = tmp_path / 'ngram' / 'table.gguf'
        ngram_path.parent.mkdir()
        ngram_path.write_bytes(b'table')

        def deny_symlink(self, target, target_is_directory=False):
            raise OSError(1314, 'A required privilege is not held by the '
                                'client')

        monkeypatch.setattr(Path, 'symlink_to', deny_symlink)
        target = ensure_second_shard(model_path, ngram_path,
                                     'model-00002-of-00002.gguf')
        assert not target.is_symlink()
        assert os.path.samefile(target, ngram_path)
        assert target.read_bytes() == b'table'

    def test_a_failed_link_reports_an_actionable_error(
            self, tmp_path, monkeypatch):
        # Both link kinds denied (e.g. a read-only models directory, or
        # the two files not on one volume): the error names the workarounds
        # instead of raising a raw OS error.
        model_path = tmp_path / 'model-00001-of-00002.gguf'
        model_path.write_bytes(b'model')
        ngram_path = tmp_path / 'ngram' / 'table.gguf'
        ngram_path.parent.mkdir()
        ngram_path.write_bytes(b'table')

        def deny_symlink(self, target, target_is_directory=False):
            raise OSError(1314, 'A required privilege is not held by the '
                                'client')

        def deny_link(src, dst, *args, **kwargs):
            raise OSError(1, 'Operation not permitted')

        monkeypatch.setattr(Path, 'symlink_to', deny_symlink)
        monkeypatch.setattr(os, 'link', deny_link)
        with pytest.raises(RuntimeError,
                           match='Could not link the n-gram table'):
            ensure_second_shard(model_path, ngram_path,
                                'model-00002-of-00002.gguf')


# --- resolve_server_binary ----------------------------------------------------------


class TestResolveServerBinary:

    def _executable(self, tmp_path):
        path = tmp_path / 'llama-server'
        path.write_bytes(b'#!/bin/sh\n')
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP
                   | stat.S_IXOTH)
        return path

    def test_a_configured_executable_wins(self, tmp_path):
        path = self._executable(tmp_path)
        assert resolve_server_binary(str(path)) == (str(path), None)

    def test_a_configured_path_that_does_not_exist_is_reported(self,
                                                               tmp_path):
        path, problem = resolve_server_binary(str(tmp_path / 'nope'))
        assert path is None
        assert 'not found' in problem
        assert 'llama-server binary path' in problem

    def test_a_configured_path_that_is_not_executable_is_reported(
            self, tmp_path):
        path = tmp_path / 'llama-server'
        path.write_bytes(b'not executable')
        found, problem = resolve_server_binary(str(path))
        assert found is None
        assert 'not found' in problem

    def test_a_blank_configured_path_falls_back_to_the_path(self, tmp_path,
                                                             monkeypatch):
        monkeypatch.setattr(server_module.shutil, 'which',
                            lambda name: '/usr/bin/llama-server')
        assert resolve_server_binary('   ') == ('/usr/bin/llama-server', None)

    def test_the_path_lookup_is_used_when_nothing_is_configured(
            self, monkeypatch):
        monkeypatch.setattr(server_module.shutil, 'which',
                            lambda name: '/usr/bin/llama-server')
        assert resolve_server_binary('') == ('/usr/bin/llama-server', None)

    def test_a_missing_binary_gets_an_actionable_message(self, monkeypatch):
        monkeypatch.setattr(server_module.shutil, 'which', lambda name: None)
        path, problem = resolve_server_binary('')
        assert path is None
        assert 'install.py' in problem
        assert 'December 2026' in problem
        assert 'llama_server_path' in problem or 'Settings' in problem


class _StubRuntime:
    """A `llama_runtime` stand-in (duck-typed): `find_server_binary` and
    `check_version` with fixed results — no network, no subprocess."""

    MINIMUM_BUILD = 13171

    def __init__(self, managed=None, managed_problem=None, build=13171,
                 version_error=None):
        self._managed = managed
        self._managed_problem = managed_problem
        self._build = build
        self._version_error = version_error
        self.version_calls = []

    def find_server_binary(self, configured_path=''):
        return self._managed, self._managed_problem

    def check_version(self, binary_path):
        self.version_calls.append(str(binary_path))
        if self._version_error is not None:
            raise self._version_error
        return self._build


class TestManagedResolution:
    """The managed-binaries step of the resolution (install.py's folder)."""

    def test_the_managed_binary_wins_over_the_path(self, monkeypatch):
        monkeypatch.setattr(server_module.shutil, 'which',
                            lambda name: '/usr/bin/llama-server')
        runtime = _StubRuntime(managed=Path('/managed/llama-server'))
        assert resolve_server_binary('', runtime=runtime) == \
            ('/managed/llama-server', None)

    def test_a_managed_miss_falls_through_to_the_path(self, monkeypatch):
        monkeypatch.setattr(server_module.shutil, 'which',
                            lambda name: '/usr/bin/llama-server')
        runtime = _StubRuntime(managed=None,
                               managed_problem='No llama.cpp binaries '
                                              'are installed.')
        assert resolve_server_binary('', runtime=runtime) == \
            ('/usr/bin/llama-server', None)

    def test_a_configured_path_wins_over_the_managed_folder(self, tmp_path):
        path = tmp_path / 'llama-server'
        path.write_bytes(b'#!/bin/sh\n')
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP
                   | stat.S_IXOTH)
        runtime = _StubRuntime(managed=Path('/managed/llama-server'))
        assert resolve_server_binary(str(path), runtime=runtime) == \
            (str(path), None)

    def test_the_not_found_message_names_the_installer(self, monkeypatch):
        monkeypatch.setattr(server_module.shutil, 'which', lambda name: None)
        runtime = _StubRuntime(managed=None,
                               managed_problem='No llama.cpp binaries '
                                              'are installed.')
        path, problem = resolve_server_binary('', runtime=runtime)
        assert path is None
        assert 'install.py' in problem
        assert 'December 2026' in problem

    def test_the_method_resolution_prefers_the_managed_binaries(
            self, monkeypatch):
        # Empty `llama_server_path`: the managed folder wins over the PATH.
        monkeypatch.setattr(server_module, '_load_llama_runtime',
                            lambda: _StubRuntime(
                                managed=Path('/managed/llama-server')))
        monkeypatch.setattr(server_module.shutil, 'which',
                            lambda name: '/usr/bin/llama-server')
        model = _make_model()
        assert model._resolve_server_binary() == ('/managed/llama-server',
                                                 None)


class TestCheckServerBuild:

    def test_the_build_number_is_verified_and_returned(self, monkeypatch,
                                                       capsys):
        runtime = _StubRuntime(build=13171)
        monkeypatch.setattr(server_module, '_load_llama_runtime',
                            lambda: runtime)
        assert check_server_build('/usr/bin/llama-server') == 13171
        assert runtime.version_calls == ['/usr/bin/llama-server']
        assert 'verified' in capsys.readouterr().out

    def test_an_old_build_raises_the_actionable_error(self, monkeypatch):
        runtime = _StubRuntime(version_error=RuntimeError(
            'older than the minimum supported build'))
        monkeypatch.setattr(server_module, '_load_llama_runtime',
                            lambda: runtime)
        with pytest.raises(RuntimeError, match='minimum supported build'):
            check_server_build('/usr/bin/llama-server')

    def test_a_missing_runtime_module_skips_the_check(self, monkeypatch,
                                                      capsys):
        monkeypatch.setattr(server_module, '_load_llama_runtime',
                            lambda: None)
        assert check_server_build('/usr/bin/llama-server') is None
        assert 'could not be checked' in capsys.readouterr().out

    def test_the_runtime_module_loads_from_the_repo_root(self):
        # The real module (stdlib-only, safe to import): loaded by file
        # location because the repo root is not on the app's sys.path.
        module = server_module._load_llama_runtime()
        assert module is not None
        assert module.MINIMUM_BUILD > 0
        assert callable(module.check_version)
        assert callable(module.find_server_binary)


class TestKillOnCloseJob:
    """The Windows job object — constants and struct layout (verified
    against the Win32 headers); the calls themselves are Windows-only."""

    def test_the_constants_match_the_win32_headers(self):
        assert server_module._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE == 0x2000
        assert server_module._JOB_OBJECT_EXTENDED_LIMIT_INFORMATION == 9

    @pytest.mark.skipif(sys.maxsize <= 2 ** 32,
                        reason='the win-x64 layout is a 64-bit layout')
    def test_the_structs_match_the_win_x64_layout(self):
        assert ctypes.sizeof(
            server_module._JobObjectBasicLimitInformation) == 64
        assert ctypes.sizeof(server_module._IoCounters) == 48
        assert ctypes.sizeof(
            server_module._JobObjectExtendedLimitInformation) == 144
        limits = server_module._JobObjectExtendedLimitInformation()
        limits.BasicLimitInformation.LimitFlags = \
            server_module._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        raw = ctypes.string_at(ctypes.byref(limits),
                               ctypes.sizeof(limits))
        # LimitFlags sits at offset 16, after the two 8-byte time limits.
        assert raw[16:20] == struct.pack('<I', 0x2000)

    def test_the_job_creation_is_a_no_op_off_windows(self, monkeypatch):
        monkeypatch.setattr(server_module.platform, 'system',
                            lambda: 'Linux')
        assert server_module._create_kill_on_close_job() is None

    def test_the_assignment_is_a_no_op_off_windows(self, monkeypatch,
                                                   capsys):
        monkeypatch.setattr(server_module.platform, 'system',
                            lambda: 'Linux')
        model = _make_model()
        model.server_process = object()
        model._assign_server_to_job()
        assert model._job_handle is None
        assert capsys.readouterr().out == ''


# --- get_default_models_directory ----------------------------------------------------


class TestGetDefaultModelsDirectory:

    def test_linux_honors_xdg_data_home(self, monkeypatch, tmp_path):
        monkeypatch.setattr(server_module.platform, 'system',
                            lambda: 'Linux')
        monkeypatch.setenv('XDG_DATA_HOME', str(tmp_path / 'xdg'))
        assert get_default_models_directory() == \
            tmp_path / 'xdg' / 'taggui-describe' / 'models'

    def test_linux_falls_back_to_the_home_directory(self, monkeypatch,
                                                   tmp_path):
        monkeypatch.setattr(server_module.platform, 'system',
                            lambda: 'Linux')
        monkeypatch.delenv('XDG_DATA_HOME', raising=False)
        monkeypatch.setattr(Path, 'home', lambda: tmp_path)
        assert get_default_models_directory() == \
            tmp_path / '.local' / 'share' / 'taggui-describe' / 'models'

    def test_windows_uses_local_app_data(self, monkeypatch, tmp_path):
        monkeypatch.setattr(server_module.platform, 'system',
                            lambda: 'Windows')
        monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local'))
        assert get_default_models_directory() == \
            tmp_path / 'local' / 'TagGUI-Describe' / 'models'

    def test_macos_uses_the_application_support_directory(
            self, monkeypatch, tmp_path):
        monkeypatch.setattr(server_module.platform, 'system',
                            lambda: 'Darwin')
        monkeypatch.setattr(Path, 'home', lambda: tmp_path)
        assert get_default_models_directory() == \
            (tmp_path / 'Library' / 'Application Support'
             / 'TagGUI-Describe' / 'models')


# --- find_free_port -------------------------------------------------------------------


def test_find_free_port_returns_a_usable_port():
    port = find_free_port()
    assert isinstance(port, int) and port > 0


# --- The Qwen4 model class --------------------------------------------------------------


class TestQwen4Class:

    def test_the_hub_layout(self):
        # Verified against the repo's file list: the IQ3_XXS build's first
        # shard, the shared mmproj, and the n-gram tables under `ngram/`
        # (the chosen size is linked as the model's second shard on
        # download).
        assert Qwen4.get_model_repo_id() == \
            'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF'
        assert Qwen4.get_model_file_name() == \
            'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
        assert Qwen4.get_vision_file_name() == \
            'mmproj-Qwen4-35B-A3B-BF16.gguf'
        assert Qwen4.get_second_shard_file_name() == \
            'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf'

    def test_the_ngram_table_follows_the_size_choice(self):
        # The table size is a setting (`llama_settings` `ngram_table`):
        # the default is BF16, the model card's recommendation, Q8_0 is
        # the smaller download, and an invalid value falls back to the
        # default (both file names are verified against the file list).
        assert _make_model().get_ngram_file_name() == \
            'ngram/Qwen4-35B-A3B-ngram-BF16.gguf'
        assert _make_model(
            llama_settings={'ngram_table': 'Q8_0'}).get_ngram_file_name() \
            == 'ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf'
        assert _make_model(
            llama_settings={'ngram_table': 'Q4_0'}).get_ngram_file_name() \
            == 'ngram/Qwen4-35B-A3B-ngram-BF16.gguf'

    def test_the_thinking_block_token_is_the_shared_qwen_one(self):
        assert Qwen4.thinking_end_token == QWEN_THINKING_END_TOKEN
        assert Qwen4.supports_reasoning_effort is True

    def test_the_settings_rows_are_the_qwen4_group_set(self):
        assert Qwen4.get_setting_groups() == QWEN4_GROUPS

    def test_the_image_token_budget(self):
        # The ceiling the server is started with (class constants for now —
        # an advanced setting is a follow-up task). No min floor: small
        # images stay native. Causal vision: the server needs no ubatch
        # override for this model.
        assert not hasattr(Qwen4, 'image_min_tokens')
        assert Qwen4.image_max_tokens == 4096
        assert Qwen4.non_causal_vision is False

    def test_the_default_prompt_asks_for_plain_text_output(self):
        # Qwen 4's own prompt (the Qwen 3.8 one has no suffix): Qwen 4 was
        # outputting markdown, which is not wanted for image captioning, so
        # the prompt asks for plain text.
        assert Qwen4.get_default_prompt() == (
            'Describe this image in extensive detail. Use explicit '
            'uncensored language without any euphemisms. Output only the '
            'image description in plain text.')


# --- The migrated llama model classes (Gemma 4 / Qwen 3.8) -------------------------


class TestGemma4Class:

    def test_the_hub_layout(self):
        # The GGUF repo's exact file names — carried verbatim from the
        # in-process backend's class.
        assert Gemma4.get_model_repo_id() == \
            'llmfan46/gemma-4-31B-it-uncensored-heretic-GGUF'
        assert Gemma4.get_model_file_name() == \
            'gemma-4-31B-it-uncensored-heretic-Q4_K_M.gguf'
        assert Gemma4.get_vision_file_name() == \
            'gemma-4-31B-it-mmproj-BF16.gguf'

    def test_it_is_a_server_subclass_with_the_gemma_thinking_token(self):
        assert issubclass(Gemma4, LlamaServerCaptioningModel)
        assert Gemma4.thinking_end_token == GEMMA_END_TOKEN
        # The Gemma 4 template takes no reasoning-effort variable.
        assert Gemma4.supports_reasoning_effort is False

    def test_the_settings_rows_are_the_llama_group_set(self):
        # No override: the server base returns LLAMA_GROUPS — the same
        # set the in-process class declared.
        assert Gemma4.get_setting_groups() == LLAMA_GROUPS

    def test_it_has_no_ngram_table(self):
        model = _make_model(model_class=Gemma4, model_id=GEMMA4_ID)
        assert model._shard_file_names() == (None, None)

    def test_the_local_mode_needs_only_model_and_mmproj(self, tmp_path):
        # No second shard: the local directory (the LM Studio layout)
        # holds just the two files.
        (tmp_path / Gemma4.get_model_file_name()).write_bytes(b'm')
        (tmp_path / Gemma4.get_vision_file_name()).write_bytes(b'mm')
        model = _make_model(models_directory_path=tmp_path,
                            model_class=Gemma4, model_id=GEMMA4_ID)
        assert model._resolve_model_files() == {
            'model': str(tmp_path / Gemma4.get_model_file_name()),
            'mmproj': str(tmp_path / Gemma4.get_vision_file_name()),
        }

    def test_the_thinking_fields_never_carry_an_effort(self):
        # The default path sends the chat-template variables; the Gemma 4
        # template takes no effort, so `enable_thinking` is all it gets —
        # even while a stale effort setting from another model is stored.
        assert _make_model(model_class=Gemma4,
                           model_id=GEMMA4_ID).get_thinking_fields() == \
            {'chat_template_kwargs': {'enable_thinking': False}}
        model = _make_model(model_class=Gemma4, model_id=GEMMA4_ID,
                            llama_settings={'enable_thinking': True,
                                            'reasoning_effort': 'high'})
        assert model.get_thinking_fields() == \
            {'chat_template_kwargs': {'enable_thinking': True}}
        assert model.thinking_enabled() is True

    def test_the_image_token_budget(self):
        # The 560 tier (one of Gemma 4's supported 70/140/280/560/1120):
        # keeps detail for larger images instead of the mmproj default cap
        # (280). The 4096 context fits the worst case (560 image tokens +
        # prompt + generation) — a 4096-token cap would not. No min floor:
        # small images stay native.
        assert not hasattr(Gemma4, 'image_min_tokens')
        assert Gemma4.image_max_tokens == 560
        # Non-causal vision → the backend passes --ubatch-size = the budget
        # (the server caps the budget to n_ubatch otherwise).
        assert Gemma4.non_causal_vision is True


class TestQwen38Class:

    def test_the_hub_layout(self):
        assert Qwen38.get_model_repo_id() == \
            'HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF'
        assert Qwen38.get_model_file_name() == \
            'Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf'
        assert Qwen38.get_vision_file_name() == \
            'mmproj-Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-BF16.gguf'

    def test_it_is_a_server_subclass_with_the_shared_qwen_token(self):
        assert issubclass(Qwen38, LlamaServerCaptioningModel)
        assert Qwen38.thinking_end_token == QWEN_THINKING_END_TOKEN
        assert Qwen38.supports_reasoning_effort is True

    def test_the_settings_rows_are_the_qwen38_group_set(self):
        assert Qwen38.get_setting_groups() == QWEN38_GROUPS

    def test_it_has_no_ngram_table(self):
        model = _make_model(model_class=Qwen38, model_id=QWEN38_ID)
        assert model._shard_file_names() == (None, None)

    def test_the_local_mode_needs_only_model_and_mmproj(self, tmp_path):
        (tmp_path / Qwen38.get_model_file_name()).write_bytes(b'm')
        (tmp_path / Qwen38.get_vision_file_name()).write_bytes(b'mm')
        model = _make_model(models_directory_path=tmp_path,
                            model_class=Qwen38, model_id=QWEN38_ID)
        assert model._resolve_model_files() == {
            'model': str(tmp_path / Qwen38.get_model_file_name()),
            'mmproj': str(tmp_path / Qwen38.get_vision_file_name()),
        }

    def test_the_effort_is_sent_only_while_thinking_is_on(self):
        # The template reads the effort in the thinking branch only, so
        # the conflict-safe path omits it while thinking is off.
        assert _make_model(model_class=Qwen38,
                           model_id=QWEN38_ID).get_thinking_fields() == \
            {'chat_template_kwargs': {'enable_thinking': False}}
        assert _make_model(model_class=Qwen38, model_id=QWEN38_ID,
                           llama_settings={'enable_thinking': True,
                                           'reasoning_effort': 'medium'}) \
            .get_thinking_fields() == \
            {'chat_template_kwargs': {'enable_thinking': True,
                                      'reasoning_effort': 'medium'}}
        # The unset effort is the template's default.
        assert _make_model(model_class=Qwen38, model_id=QWEN38_ID,
                           llama_settings={'enable_thinking': True}) \
            .get_thinking_fields() == \
            {'chat_template_kwargs': {'enable_thinking': True,
                                      'reasoning_effort': 'xhigh'}}

    def test_an_effort_invalid_for_qwen38_falls_back_to_the_default(self):
        # 'high' is a Qwen 4 value; the Qwen 3.8 template raises on it.
        model = _make_model(model_class=Qwen38, model_id=QWEN38_ID,
                            llama_settings={'enable_thinking': True,
                                            'reasoning_effort': 'high'})
        assert model.get_thinking_fields() == \
            {'chat_template_kwargs': {'enable_thinking': True,
                                      'reasoning_effort': 'xhigh'}}

    def test_the_image_token_budget(self):
        # The same ceiling Qwen4 uses (class constants for now — an
        # advanced setting is a follow-up task). No min floor: small
        # images stay native. Causal vision: the server needs no ubatch
        # override for this model.
        assert not hasattr(Qwen38, 'image_min_tokens')
        assert Qwen38.image_max_tokens == 4096
        assert Qwen38.non_causal_vision is False


# --- The model instance ---------------------------------------------------------------


class TestModelInstance:

    def test_the_constructor_reads_the_settings(self):
        model = _make_model()
        assert model.max_tokens == 2048
        assert model.temperature == 1.0
        assert model.top_k == 20
        assert model.top_p == 0.95
        assert model.repeat_penalty == 1.0
        assert model.seed == 0
        assert model.enable_thinking is False
        assert model.llama_settings['ngram_table'] == 'BF16'
        assert model.server_process is None

    def test_the_request_fields_carry_the_effort_body_field(self):
        # The model card's documented flow, verified against the pinned
        # build (b13171's `common/chat.cpp` parses the top-level field):
        # the effort is sent as a chat-completion body field and
        # `enable_thinking` is deliberately not sent — the server's
        # `--reasoning` default (auto) enables thinking for templates
        # that support it. An unset effort is the model's default
        # (`high`, its card's default).
        assert _make_model().get_thinking_fields() == \
            {'reasoning_effort': 'high'}
        assert _make_model(llama_settings={
            'reasoning_effort': 'xhigh'}).get_thinking_fields() == \
            {'reasoning_effort': 'xhigh'}
        # 'off' is the thinking-off value — passed through like any other.
        assert _make_model(llama_settings={
            'reasoning_effort': 'off'}).get_thinking_fields() == \
            {'reasoning_effort': 'off'}

    def test_an_effort_invalid_for_qwen4_falls_back_to_the_default(self):
        # 'medium' is a Qwen 3.8 value; the Qwen 4 template raises on it.
        model = _make_model(llama_settings={'reasoning_effort': 'medium'})
        assert model.get_thinking_fields() == {'reasoning_effort': 'high'}

    def test_thinking_enabled_follows_the_effort_not_the_setting(self):
        # Qwen4 has no thinking checkbox: any effort other than 'off'
        # expects the block — including while the (unused for this model)
        # enable-thinking setting holds a stale value from another model.
        assert _make_model().thinking_enabled() is True
        assert _make_model(llama_settings={
            'reasoning_effort': 'off'}).thinking_enabled() is False
        assert _make_model(llama_settings={
            'enable_thinking': True}).thinking_enabled() is True
        assert _make_model(llama_settings={
            'enable_thinking': True,
            'reasoning_effort': 'off'}).thinking_enabled() is False

    def test_the_base_request_fields_are_the_template_variables(self):
        # The base class sends the thinking settings as chat-template
        # variables; Qwen4 overrides this (see above).
        model = _make_model(model_class=LlamaServerCaptioningModel)
        assert model.get_thinking_fields() == \
            {'chat_template_kwargs': {'enable_thinking': False}}

    def test_the_request_carries_the_thinking_fields(self, monkeypatch):
        # The payload wiring: the thinking fields are merged into the
        # chat-completion body.
        model = _make_model()
        captured = {}

        def fake_post_json(path, payload):
            captured['path'] = path
            captured['payload'] = payload
            return _response('A cat sitting on a mat.')

        monkeypatch.setattr(model, '_post_json', fake_post_json)
        caption, console = model.generate_caption(
            [{'role': 'user', 'content': 'describe'}], '')
        assert captured['path'] == '/v1/chat/completions'
        assert captured['payload']['reasoning_effort'] == 'high'
        assert 'chat_template_kwargs' not in captured['payload']
        assert caption == 'A cat sitting on a mat.'

    def test_update_caption_settings_applies_the_new_settings(self):
        model = _make_model()
        model.update_caption_settings(_caption_settings(
            seed=7,
            generation_parameters={'max_new_tokens': 512,
                                  'temperature': 0.7, 'top_k': 40,
                                  'top_p': 0.9,
                                  'repetition_penalty': 1.1},
            llama_settings={'enable_thinking': True,
                            'reasoning_effort': 'low'}))
        assert model.max_tokens == 512
        assert model.temperature == 0.7
        assert model.seed == 7
        assert model.enable_thinking is True
        assert model.get_template_variables() == {
            'enable_thinking': True, 'reasoning_effort': 'low'}

    def test_the_local_mode_resolves_the_file_names(self, tmp_path):
        (tmp_path / Qwen4.get_model_file_name()).write_bytes(b'm')
        (tmp_path / Qwen4.get_vision_file_name()).write_bytes(b'mm')
        (tmp_path / Qwen4.get_second_shard_file_name()).write_bytes(b'ng')
        model = _make_model(models_directory_path=tmp_path)
        paths = model._resolve_model_files()
        assert paths == {
            'model': str(tmp_path / Qwen4.get_model_file_name()),
            'mmproj': str(tmp_path / Qwen4.get_vision_file_name()),
            'second_shard': str(
                tmp_path / Qwen4.get_second_shard_file_name()),
        }

    def test_the_local_mode_requires_the_model_file(self, tmp_path):
        model = _make_model(models_directory_path=tmp_path)
        with pytest.raises(RuntimeError, match='model file was not found'):
            model._resolve_model_files()

    def test_the_local_mode_requires_the_vision_file(self, tmp_path):
        (tmp_path / Qwen4.get_model_file_name()).write_bytes(b'm')
        model = _make_model(models_directory_path=tmp_path)
        with pytest.raises(RuntimeError,
                           match=r'vision \(mmproj\) file was not found'):
            model._resolve_model_files()

    def test_the_local_mode_requires_the_second_shard(self, tmp_path):
        # The n-gram table must sit next to the model under the shard
        # name (the LM Studio rename flow); the error names it.
        (tmp_path / Qwen4.get_model_file_name()).write_bytes(b'm')
        (tmp_path / Qwen4.get_vision_file_name()).write_bytes(b'mm')
        model = _make_model(models_directory_path=tmp_path)
        with pytest.raises(RuntimeError,
                           match=Qwen4.get_second_shard_file_name()):
            model._resolve_model_files()

    def test_the_ngram_hooks_must_be_set_together(self, tmp_path):
        # The two shard hooks are independent (both default to None), but
        # a model with an n-gram table needs both: overriding only one
        # would otherwise fail deep in the loading path with a TypeError
        # (a file name combined with a Path). The error names the hooks.
        for model_class in (_NgramWithoutShardName, _ShardNameWithoutNgram):
            model = _make_model(models_directory_path=tmp_path,
                                model_class=model_class)
            with pytest.raises(RuntimeError, match=(
                    'n-gram table hooks must be set together')):
                model._resolve_model_files()

    def test_the_error_message_reports_a_missing_server_binary(self,
                                                               settings):
        settings.setValue('llama_server_path', '/nonexistent/llama-server')
        model = _make_model()
        problem = model.get_error_message()
        assert problem is not None
        assert 'not found' in problem

    def test_the_error_message_reports_no_binary_on_the_path(
            self, monkeypatch):
        # No managed binaries either: the stub stands in for "llama_runtime
        # found nothing", so the PATH lookup is what gets exercised.
        monkeypatch.setattr(server_module, '_load_llama_runtime',
                            lambda: None)
        monkeypatch.setattr(server_module.shutil, 'which', lambda name: None)
        model = _make_model()
        problem = model.get_error_message()
        assert problem is not None
        assert 'No llama-server binary found' in problem
        assert 'install.py' in problem

    def test_the_error_message_is_none_when_the_binary_exists(
            self, settings, monkeypatch):
        monkeypatch.setattr(server_module, '_load_llama_runtime',
                            lambda: None)
        monkeypatch.setattr(server_module.shutil, 'which',
                            lambda name: '/usr/bin/llama-server')
        model = _make_model()
        assert model.get_error_message() is None


# --- The download path (stubbed `snapshot_download`) -------------------------------


class TestDownloadModelFiles:

    @staticmethod
    def _fake_download(model, missing_ngram: bool, calls: list | None = None):
        """A `snapshot_download` stand-in that places the model and vision
        files under `local_dir` — optionally leaving the n-gram table out
        (the pattern-matches-nothing case) — recording the `allow_patterns`
        it was given when `calls` is passed."""

        def fake_snapshot_download(repo_id, allow_patterns, local_dir):
            if calls is not None:
                calls.append(list(allow_patterns))
            local = Path(local_dir)
            local.mkdir(parents=True, exist_ok=True)
            (local / Qwen4.get_model_file_name()).write_bytes(b'm')
            (local / Qwen4.get_vision_file_name()).write_bytes(b'mm')
            if not missing_ngram:
                ngram = local / model.get_ngram_file_name()
                ngram.parent.mkdir(parents=True, exist_ok=True)
                ngram.write_bytes(b'ng')

        return fake_snapshot_download

    def test_a_ngram_pattern_matching_nothing_is_an_error(
            self, tmp_path, monkeypatch):
        # `snapshot_download` skips an `allow_patterns` entry that matches
        # nothing in the repository, so a wrong n-gram file name would
        # leave the table missing — the guard turns that into an
        # actionable error instead of a broken symlink and an obscure
        # server load failure.
        monkeypatch.setattr(server_module, 'get_default_models_directory',
                            lambda: tmp_path)
        model = _make_model()
        monkeypatch.setattr('huggingface_hub.snapshot_download',
                            self._fake_download(model, missing_ngram=True))
        with pytest.raises(RuntimeError,
                           match='n-gram table was not downloaded'):
            model._download_model_files()

    def test_the_download_links_the_ngram_table_as_the_second_shard(
            self, tmp_path, monkeypatch):
        monkeypatch.setattr(server_module, 'get_default_models_directory',
                            lambda: tmp_path)
        model = _make_model()
        monkeypatch.setattr('huggingface_hub.snapshot_download',
                            self._fake_download(model, missing_ngram=False))
        paths = model._download_model_files()
        assert Path(paths['model']).is_file()
        assert Path(paths['mmproj']).is_file()
        second_shard = Path(paths['second_shard'])
        ngram_path = (tmp_path / Qwen4.get_model_repo_id()
                      / model.get_ngram_file_name())
        assert second_shard.is_symlink()
        assert second_shard.resolve() == ngram_path.resolve()
        assert second_shard.read_bytes() == b'ng'

    def test_the_chosen_table_is_downloaded_and_linked(
            self, tmp_path, monkeypatch):
        # The size choice picks the table the download requests and links
        # as the second shard (BF16 here — the model card's recommendation).
        monkeypatch.setattr(server_module, 'get_default_models_directory',
                            lambda: tmp_path)
        model = _make_model(llama_settings={'ngram_table': 'BF16'})
        calls = []
        monkeypatch.setattr('huggingface_hub.snapshot_download',
                            self._fake_download(model, missing_ngram=False,
                                               calls=calls))
        paths = model._download_model_files()
        assert model.get_ngram_file_name() in calls[0]
        second_shard = Path(paths['second_shard'])
        ngram_path = (tmp_path / Qwen4.get_model_repo_id()
                      / 'ngram/Qwen4-35B-A3B-ngram-BF16.gguf')
        assert second_shard.resolve() == ngram_path.resolve()
        assert second_shard.read_bytes() == b'ng'

    def test_the_ssd_warning_is_printed_before_the_download(
            self, tmp_path, monkeypatch, capsys):
        # The table is memory-mapped from the SSD at runtime — the one-line
        # warning must reach the console before the download starts.
        monkeypatch.setattr(server_module, 'get_default_models_directory',
                            lambda: tmp_path)
        model = _make_model()
        captured = []

        def fake_snapshot_download(repo_id, allow_patterns, local_dir):
            captured.append(capsys.readouterr().out)
            local = Path(local_dir)
            local.mkdir(parents=True, exist_ok=True)
            (local / Qwen4.get_model_file_name()).write_bytes(b'm')
            (local / Qwen4.get_vision_file_name()).write_bytes(b'mm')
            ngram = local / model.get_ngram_file_name()
            ngram.parent.mkdir(parents=True, exist_ok=True)
            ngram.write_bytes(b'ng')

        monkeypatch.setattr('huggingface_hub.snapshot_download',
                            fake_snapshot_download)
        model._download_model_files()
        assert 'SSD' in captured[0]
        assert 'Downloading' in captured[0]


class _FakeServerProcess:

    def __init__(self, running=True):
        self.running = running
        self.terminated = False
        self.killed = False

    def poll(self):
        return None if self.running else 0

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        self.running = False


class TestCleanup:

    def test_no_process_is_a_no_op(self):
        model = _make_model()
        assert model.cleanup() is None
        assert model.server_process is None

    def test_a_running_server_is_terminated(self):
        model = _make_model()
        process = _FakeServerProcess()
        model.server_process = process
        model.cleanup()
        assert process.terminated
        assert model.server_process is None

    def test_an_already_dead_server_is_left_alone(self):
        model = _make_model()
        process = _FakeServerProcess(running=False)
        model.server_process = process
        model.cleanup()
        assert not process.terminated
        assert model.server_process is None

    def test_cleanup_never_raises(self):
        model = _make_model()

        class Exploding:
            def poll(self):
                raise OSError('boom')

        model.server_process = Exploding()
        assert model.cleanup() is None


# --- The request error paths -----------------------------------------------------------


class TestPostJsonErrors:

    def test_an_http_error_reports_the_status_and_detail(self, monkeypatch):
        model = _make_model()
        model.server_url = 'http://127.0.0.1:1'

        def fake_urlopen(request, timeout=None):
            raise urllib.error.HTTPError(
                request.full_url, 500, 'Internal Server Error', {},
                io.BytesIO(b'{"error": "boom"}'))

        monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)
        with pytest.raises(RuntimeError, match='HTTP 500'):
            model._post_json('/v1/chat/completions', {'messages': []})

    def test_an_unreachable_server_is_reported(self, monkeypatch):
        model = _make_model()
        model.server_url = 'http://127.0.0.1:1'

        def fake_urlopen(request, timeout=None):
            raise urllib.error.URLError('Connection refused')

        monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)
        with pytest.raises(RuntimeError, match='Cannot reach the llama-server'):
            model._post_json('/v1/chat/completions', {'messages': []})


# --- The API key and the request headers ----------------------------------------------


class TestAuthHeaders:

    def test_no_key_means_no_headers(self):
        model = _make_model()
        assert model._auth_headers() == {}

    def test_the_key_is_a_bearer_token(self):
        model = _make_model()
        model.api_key = 'secret'
        assert model._auth_headers() == {'Authorization': 'Bearer secret'}


class _FakeResponse:
    """A `urlopen` response stand-in: a JSON payload and a status code,
    usable as a context manager. Both `status` and `code` exist — the
    readiness check reads `status` but evaluates `code` as the getattr
    default (eagerly), so a fake missing it would look like a failure."""

    def __init__(self, payload, status=200):
        self._payload = payload
        self.status = status
        self.code = status

    def read(self):
        return json.dumps(self._payload).encode('utf-8')

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class TestAuthenticatedRequests:

    def _capture_urlopen(self, monkeypatch, captured):
        def fake_urlopen(request, timeout=None):
            captured['request'] = request
            return _FakeResponse(
                {'choices': [{'message': {'content': 'A cat.'}}]})

        monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)

    def test_the_post_carries_the_api_key(self, monkeypatch):
        model = _make_model()
        model.server_url = 'http://127.0.0.1:1'
        model.api_key = 'secret'
        captured = {}
        self._capture_urlopen(monkeypatch, captured)
        model._post_json('/v1/chat/completions', {'messages': []})
        assert captured['request'].get_header(
            'Authorization') == 'Bearer secret'

    def test_the_post_without_a_key_has_no_auth_header(self, monkeypatch):
        model = _make_model()
        model.server_url = 'http://127.0.0.1:1'
        captured = {}
        self._capture_urlopen(monkeypatch, captured)
        model._post_json('/v1/chat/completions', {'messages': []})
        assert captured['request'].get_header('Authorization') is None

    def test_the_health_check_carries_the_api_key(self, monkeypatch):
        model = _make_model()
        model.server_url = 'http://127.0.0.1:1'
        model.api_key = 'secret'
        captured = {}
        self._capture_urlopen(monkeypatch, captured)
        assert model._is_ready() is True
        assert captured['request'].get_header(
            'Authorization') == 'Bearer secret'

    def test_an_unreachable_health_check_is_not_ready(self, monkeypatch):
        model = _make_model()
        model.server_url = 'http://127.0.0.1:1'

        def fake_urlopen(request, timeout=None):
            raise urllib.error.URLError('Connection refused')

        monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)
        assert model._is_ready() is False


# --- The output pump --------------------------------------------------------------------


class TestPumpServerOutput:

    def test_the_server_lines_are_printed(self, capsys):
        model = _make_model()

        class StdoutFake:
            def __init__(self):
                self.stdout = io.StringIO('loading model...\nserving\n')

        model.server_process = StdoutFake()
        model._pump_server_output()
        out = capsys.readouterr().out
        assert 'loading model...' in out
        assert 'serving' in out

    def test_a_broken_stream_never_raises(self):
        model = _make_model()

        class ExplodingStream:
            def __iter__(self):
                raise OSError('boom')

            def close(self):
                pass

        class ProcessFake:
            def __init__(self):
                self.stdout = ExplodingStream()

        model.server_process = ProcessFake()
        assert model._pump_server_output() is None


# --- The server start --------------------------------------------------------------------


class TestStartServer:

    def _fake_popen(self, monkeypatch, captured):
        class FakeProcess:
            # No stdout: the pump thread returns immediately.
            stdout = None

        def fake_popen(cmd, **kwargs):
            captured['cmd'] = cmd
            captured['kwargs'] = kwargs
            return FakeProcess()

        monkeypatch.setattr(server_module.subprocess, 'Popen', fake_popen)

    def test_linux_passes_the_parent_death_signal(self, monkeypatch, capsys):
        captured = {}
        self._fake_popen(monkeypatch, captured)
        monkeypatch.setattr(server_module.platform, 'system',
                            lambda: 'Linux')
        model = _make_model()
        model._start_server('/usr/bin/llama-server',
                            ['--model', 'm', '--api-key', 'secret'])
        assert captured['kwargs']['preexec_fn'] is \
            server_module._set_parent_death_signal
        out = capsys.readouterr().out
        assert '****' in out
        assert 'secret' not in out

    def test_windows_does_not_pass_preexec_fn(self, monkeypatch, capsys):
        # Popen raises ValueError for preexec_fn on Windows; the job
        # assignment replaces it there. Without a readable process handle
        # the assignment notes and moves on (best effort, no crash).
        captured = {}
        self._fake_popen(monkeypatch, captured)
        monkeypatch.setattr(server_module.platform, 'system',
                            lambda: 'Windows')
        monkeypatch.setattr(server_module, '_create_kill_on_close_job',
                            lambda: None)
        model = _make_model()
        model._start_server('/usr/bin/llama-server', ['--model', 'm'])
        assert 'preexec_fn' not in captured['kwargs']
        assert 'Note' in capsys.readouterr().out


# --- The vision ubatch wiring ----------------------------------------------------------


class TestVisionUbatchWiring:

    def _stub_load_path(self, model, monkeypatch, captured):
        """Stub everything `load_processor_and_model` needs besides the
        argument computation — the binary resolution, the build check, the
        file resolution, the port, the launch and the readiness wait —
        capturing the args the real server would be started with."""
        monkeypatch.setattr(model, '_resolve_server_binary',
                            lambda: ('/usr/bin/llama-server', None))
        monkeypatch.setattr(server_module, 'check_server_build',
                            lambda path: None)
        monkeypatch.setattr(model, '_resolve_model_files',
                            lambda: {'model': '/m.gguf',
                                     'mmproj': '/mmproj.gguf'})
        monkeypatch.setattr(server_module, 'find_free_port', lambda: 1234)
        monkeypatch.setattr(model, '_start_server',
                            lambda path, args: captured.update(
                                server_path=path, args=args))
        monkeypatch.setattr(model, '_wait_until_ready', lambda: None)

    def test_gemma4_starts_with_the_560_budget_and_the_ubatch(
            self, monkeypatch):
        # The end-to-end wiring: the non-causal-vision model's budget is
        # passed as --image-max-tokens AND as --ubatch-size — without the
        # ubatch the server would cap the budget (560 > the default
        # n_ubatch 512, so it would be clamped back to 512).
        captured = {}
        model = _make_model(model_class=Gemma4, model_id=GEMMA4_ID)
        self._stub_load_path(model, monkeypatch, captured)
        model.load_processor_and_model()
        args = captured['args']
        assert captured['server_path'] == '/usr/bin/llama-server'
        assert _flag_value(args, '--image-max-tokens') == '560'
        assert _flag_value(args, '--ubatch-size') == '560'
        assert '--image-min-tokens' not in args

    def test_qwen4_starts_with_the_ceiling_and_no_ubatch(self, monkeypatch):
        # The causal-vision model passes the ceiling only — no ubatch
        # override (its vision does not need the image in one ubatch).
        captured = {}
        model = _make_model()
        self._stub_load_path(model, monkeypatch, captured)
        model.load_processor_and_model()
        args = captured['args']
        assert _flag_value(args, '--image-max-tokens') == '4096'
        assert '--ubatch-size' not in args

    def test_a_non_causal_model_without_a_budget_passes_no_ubatch(self):
        # The getattr fallback: a non-causal model that declares no budget
        # attribute must not raise — it passes no ubatch flag.
        model = _make_model(model_class=_NonCausalWithoutBudget)
        assert model.get_vision_ubatch() is None
