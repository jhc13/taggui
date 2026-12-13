"""
The llama-server captioning backend
(`auto_captioning/llama_server_captioning_model.py`) and the Qwen4 model
class: the server-argument builder, the response/thinking split, the
second-shard layout, the server-binary resolution, the models-directory
default, the model-instance wiring (template variables, settings updates,
local-file resolution, the shard-hook pair validation, cleanup) and the
request error paths. The download path is covered with a stubbed
`snapshot_download` (no network, no `huggingface_hub` download). No server
is started and no model is loaded — the lifecycle is covered by its pure
helpers; the worker protocol around it is covered by
`test_subprocess_manager.py` and `test_model_worker.py`. The module never
imports `llama_cpp`, and its one heavy dependency (`huggingface_hub`,
download path only) is imported lazily — `test_import_isolation.py`
checks that in a clean subprocess.
"""
import io
import multiprocessing as mp
import stat
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from auto_captioning import llama_server_captioning_model as server_module
from auto_captioning.llama_server_captioning_model import (
    build_server_args, ensure_second_shard, find_free_port,
    get_default_models_directory, resolve_server_binary,
    split_server_response)
from auto_captioning.llama_settings import (DEFAULT_LLAMA_SETTINGS,
                                            QWEN_THINKING_END_TOKEN)
from auto_captioning.models.qwen_4 import Qwen4
from auto_captioning.settings_group import QWEN4_GROUPS
from auto_captioning.worker_context import WorkerContext

QWEN4_ID = 'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO'

# The thinking-block end token, built from parts so no file contains the
# raw marker (the same convention as `test_llama_settings.py`).
END_TOKEN = '<' + '/think' + '>'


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
        assert 'December 2026' in problem
        assert 'llama_server_path' in problem or 'Settings' in problem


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
        # shard, the shared mmproj, and the full-size BF16 n-gram table
        # under `ngram/` (linked as the model's second shard on download).
        assert Qwen4.get_model_repo_id() == \
            'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF'
        assert Qwen4.get_model_file_name() == \
            'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
        assert Qwen4.get_vision_file_name() == \
            'mmproj-Qwen4-35B-A3B-BF16.gguf'
        assert Qwen4.get_ngram_file_name() == \
            'ngram/Qwen4-35B-A3B-ngram-BF16.gguf'
        assert Qwen4.get_second_shard_file_name() == \
            'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf'

    def test_the_thinking_block_token_is_the_shared_qwen_one(self):
        assert Qwen4.thinking_end_token == QWEN_THINKING_END_TOKEN
        assert Qwen4.supports_reasoning_effort is True

    def test_the_settings_rows_are_the_qwen4_group_set(self):
        assert Qwen4.get_setting_groups() == QWEN4_GROUPS

    def test_the_image_token_budget(self):
        # The raised budget the server is started with (class constants
        # for now — see the module docstring).
        assert Qwen4.image_min_tokens == 1024
        assert Qwen4.image_max_tokens == 4096

    def test_the_default_prompt_is_the_shared_captioner_prompt(self):
        # The same default prompt the Qwen 3.8 uses.
        assert Qwen4.get_default_prompt() == (
            'Describe this image in extensive detail. Use explicit '
            'uncensored language without any euphmisms. Output only the '
            'image description.')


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
        assert model.server_process is None

    def test_the_template_variables_follow_the_thinking_settings(self):
        model = _make_model()
        assert model.get_template_variables() == {'enable_thinking': False}
        model = _make_model(llama_settings={'enable_thinking': True})
        assert model.get_template_variables() == {
            'enable_thinking': True, 'reasoning_effort': 'xhigh'}

    def test_an_effort_invalid_for_qwen4_falls_back_to_the_default(self):
        # 'medium' is a Qwen 3.8 value; the Qwen 4 template raises on it.
        model = _make_model(llama_settings={'enable_thinking': True,
                                            'reasoning_effort': 'medium'})
        assert model.get_template_variables() == {
            'enable_thinking': True, 'reasoning_effort': 'xhigh'}

    def test_an_effort_valid_for_qwen4_is_kept(self):
        model = _make_model(llama_settings={'enable_thinking': True,
                                            'reasoning_effort': 'high'})
        assert model.get_template_variables() == {
            'enable_thinking': True, 'reasoning_effort': 'high'}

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
        monkeypatch.setattr(server_module.shutil, 'which', lambda name: None)
        model = _make_model()
        problem = model.get_error_message()
        assert problem is not None
        assert 'No llama-server binary found' in problem

    def test_the_error_message_is_none_when_the_binary_exists(
            self, settings, monkeypatch):
        monkeypatch.setattr(server_module.shutil, 'which',
                            lambda name: '/usr/bin/llama-server')
        model = _make_model()
        assert model.get_error_message() is None


# --- The download path (stubbed `snapshot_download`) -------------------------------


class TestDownloadModelFiles:

    @staticmethod
    def _fake_download(missing_ngram: bool):
        """A `snapshot_download` stand-in that places the model and vision
        files under `local_dir` — optionally leaving the n-gram table out
        (the pattern-matches-nothing case)."""

        def fake_snapshot_download(repo_id, allow_patterns, local_dir):
            local = Path(local_dir)
            local.mkdir(parents=True, exist_ok=True)
            (local / Qwen4.get_model_file_name()).write_bytes(b'm')
            (local / Qwen4.get_vision_file_name()).write_bytes(b'mm')
            if not missing_ngram:
                ngram = local / Qwen4.get_ngram_file_name()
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
        monkeypatch.setattr('huggingface_hub.snapshot_download',
                            self._fake_download(missing_ngram=True))
        model = _make_model()
        with pytest.raises(RuntimeError,
                           match='n-gram table was not downloaded'):
            model._download_model_files()

    def test_the_download_links_the_ngram_table_as_the_second_shard(
            self, tmp_path, monkeypatch):
        monkeypatch.setattr(server_module, 'get_default_models_directory',
                            lambda: tmp_path)
        monkeypatch.setattr('huggingface_hub.snapshot_download',
                            self._fake_download(missing_ngram=False))
        model = _make_model()
        paths = model._download_model_files()
        assert Path(paths['model']).is_file()
        assert Path(paths['mmproj']).is_file()
        second_shard = Path(paths['second_shard'])
        ngram_path = (tmp_path / Qwen4.get_model_repo_id()
                      / Qwen4.get_ngram_file_name())
        assert second_shard.is_symlink()
        assert second_shard.resolve() == ngram_path.resolve()
        assert second_shard.read_bytes() == b'ng'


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
