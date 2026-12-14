"""
`ModelSubprocessManager` (the worker-process supervisor) against a fake
worker *process* that speaks the real request/response queue protocol
(`('loaded',)`, `('log', ...)`, `('caption', ...)`, `('load_error', ...)`,
`('shutdown',)`). The `spawn` context's `Process` is replaced with a
threaded stand-in; the queues and the cancel event are real
`multiprocessing` objects, so the manager's own code — the config
signature, the reuse path, the caption round-trip, the teardown — runs
unchanged. No model is loaded and no real subprocess is spawned.
"""
import multiprocessing as mp
import queue
import threading
import time
from time import perf_counter

import pytest

from auto_captioning.model_subprocess_manager import (ModelSubprocessManager,
                                                      _config_signature)

BASE_SETTINGS = {
    'model_id': 'owner/model',
    'device': 'CPU',
    'load_in_4_bit': False,
    'gpu_index': 0,
    'prompt': 'the prompt',
    'caption_position': 'Insert before first tag',
}


class _FakeProcess:
    """Speaks the worker protocol in a thread instead of a process.

    Class attributes `fail_load` / `die_immediately` (managed by the
    `manager` fixture) select the failure modes; `received` records every
    request the "worker" got, so the tests can assert on the protocol.
    """

    fail_load = None
    die_immediately = False

    def __init__(self, target, args, daemon=False):
        self.target = target
        self.args = args
        self.daemon = daemon
        self.received = []
        self.error_caption = None
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self):
        request_q, response_q = self.args[0], self.args[1]
        if self.die_immediately:
            return
        if self.fail_load is not None:
            response_q.put(('load_error', self.fail_load))
        else:
            response_q.put(('log', 'loading model'))
            response_q.put(('loaded',))
        while not self._stop.is_set():
            try:
                message = request_q.get(timeout=0.05)
            except queue.Empty:
                continue
            self.received.append(message)
            kind = message[0]
            if kind == 'caption':
                if self.error_caption is not None:
                    response_q.put(('caption_error', self.error_caption))
                else:
                    payload = message[1]
                    response_q.put(('caption',
                                    f'caption of {payload["path"]}',
                                    f'console of {payload["path"]}'))
            elif kind == 'shutdown':
                response_q.put(('exiting',))
                self._stop.set()
                break

    def is_alive(self):
        return self._thread is not None and self._thread.is_alive()

    def terminate(self):
        self._stop.set()

    def kill(self):
        self._stop.set()

    def join(self, timeout=None):
        if self._thread is not None:
            self._thread.join(timeout)


class _FakeSpawnContext:
    def __init__(self):
        self.processes = []

    def Queue(self):
        return mp.Queue()

    def Event(self):
        return mp.Event()

    def Process(self, target=None, args=(), daemon=False):
        process = _FakeProcess(target, args, daemon=daemon)
        self.processes.append(process)
        return process


@pytest.fixture
def manager():
    _FakeProcess.fail_load = None
    _FakeProcess.die_immediately = False
    context = _FakeSpawnContext()
    manager = ModelSubprocessManager()
    manager._mp = context
    # Test-only handle to the spawned fake processes (the manager itself
    # only reads `_mp`).
    manager._context = context
    yield manager
    manager.shutdown()
    _FakeProcess.fail_load = None
    _FakeProcess.die_immediately = False


def _wait_for(process, count: int, timeout: float = 5.0) -> bool:
    """Wait until the fake worker has consumed `count` requests.

    `mp.Queue.put` hands the payload to a feeder thread, so a request the
    manager just put is not visible to the worker (or to its `received`
    record) until the worker's `get` runs.
    """
    deadline = perf_counter() + timeout
    while len(process.received) < count:
        if perf_counter() >= deadline:
            return False
        time.sleep(0.005)
    return True


def _ensure(manager, **overrides):
    settings = {**BASE_SETTINGS, **overrides}
    logs, errors = [], []
    ok = manager.ensure_model(settings, '/models', ', ',
                              log=logs.append, on_load_error=errors.append)
    return ok, logs, errors, settings


# --- _config_signature -----------------------------------------------------------


class TestConfigSignature:

    def test_only_the_process_level_keys_matter(self):
        assert _config_signature(BASE_SETTINGS) == _config_signature({
            **BASE_SETTINGS, 'prompt': 'another prompt',
            'generation_parameters': {'max_new_tokens': 64}})

    def test_each_process_level_key_changes_the_signature(self):
        base = _config_signature(BASE_SETTINGS)
        assert _config_signature({**BASE_SETTINGS, 'model_id': 'other'}) \
            != base
        assert _config_signature({**BASE_SETTINGS, 'device': 'GPU'}) != base
        assert _config_signature(
            {**BASE_SETTINGS, 'load_in_4_bit': True}) != base
        assert _config_signature({**BASE_SETTINGS, 'gpu_index': 1}) != base

    def test_the_llama_model_load_settings_change_the_signature(self):
        # They are `Llama` constructor arguments, so an already-loaded
        # model cannot pick them up.
        base = _config_signature(BASE_SETTINGS)
        for key, value in (('n_ctx', 8192), ('n_gpu_layers', 12),
                           ('kv_cache_type', 'Q8_0')):
            assert _config_signature({
                **BASE_SETTINGS, 'llama_settings': {key: value}}) != base

    def test_the_ngram_table_choice_changes_the_signature(self):
        # The llama-server backend links the chosen table as the model's
        # second shard at load time; a running server has already mapped
        # the old one, so a change must spawn a fresh worker.
        assert _config_signature({
            **BASE_SETTINGS,
            'llama_settings': {'ngram_table': 'BF16'}}) != \
            _config_signature(BASE_SETTINGS)

    def test_the_llama_thinking_settings_do_not_change_the_signature(self):
        # The thinking settings are chat-template variables the worker
        # updates in place on the reuse path — no process restart.
        assert _config_signature({
            **BASE_SETTINGS,
            'llama_settings': {'enable_thinking': True,
                               'reasoning_effort': 'medium'}}) == \
            _config_signature(BASE_SETTINGS)

    def test_a_missing_llama_section_counts_as_unset(self):
        assert _config_signature({
            **BASE_SETTINGS, 'llama_settings': None}) == \
            ('owner/model', 'CPU', False, 0, None, None, None, None)
        assert _config_signature(BASE_SETTINGS) == \
            ('owner/model', 'CPU', False, 0, None, None, None, None)


# --- ensure_model / reuse ---------------------------------------------------------


class TestEnsureModel:

    def test_loads_until_loaded(self, manager):
        ok, logs, errors, _ = _ensure(manager)
        assert ok is True
        assert errors == []
        assert logs == ['loading model']
        assert manager.is_alive()
        assert manager.process is manager._context.processes[0]
        assert manager.current_signature == _config_signature(BASE_SETTINGS)

    def test_same_signature_reuses_the_worker(self, manager):
        _ensure(manager)
        processes = manager._context.processes
        # `prompt` is not in the signature: the worker is reused and just
        # gets an `update-settings` request.
        ok, _, errors, settings = _ensure(manager, prompt='a new prompt')
        assert ok is True
        assert errors == []
        assert len(processes) == 1
        assert _wait_for(processes[0], 1)
        assert processes[0].received[0][0] == 'update-settings'
        # The request went through a real (pickling) `mp.Queue`, so the
        # payload is a copy — compare by value.
        assert processes[0].received[0][1] == settings
        assert processes[0].received[0][2] == ', '

    def test_changed_signature_spawns_a_fresh_worker(self, manager):
        _ensure(manager)
        first = manager._context.processes[0]
        ok, _, errors, _ = _ensure(manager, gpu_index=1)
        assert ok is True
        assert errors == []
        assert len(manager._context.processes) == 2
        assert manager.process is manager._context.processes[1]
        # The old worker was asked to shut down (freeing its VRAM).
        assert ('shutdown',) in first.received

    def test_a_changed_ngram_table_choice_spawns_a_fresh_worker(self, manager):
        # The choice only applies on a fresh load — the download path
        # re-links the second shard (`ensure_second_shard`) — so the reuse
        # path must not serve it: the running server would keep mapping the
        # old table.
        _ensure(manager)
        first = manager._context.processes[0]
        ok, _, errors, _ = _ensure(
            manager, llama_settings={'ngram_table': 'BF16'})
        assert ok is True
        assert errors == []
        assert len(manager._context.processes) == 2
        assert manager.process is manager._context.processes[1]
        assert ('shutdown',) in first.received

    def test_load_error_reports_and_tears_down(self, manager):
        _FakeProcess.fail_load = 'the model load blew up'
        ok, logs, errors, _ = _ensure(manager)
        assert ok is False
        assert errors == ['the model load blew up']
        assert 'loading model' not in logs
        assert not manager.is_alive()
        assert manager.process is None
        assert manager.current_signature is None

    def test_worker_dying_without_a_final_message_is_a_load_error(
            self, manager):
        _FakeProcess.die_immediately = True
        start = perf_counter()
        ok, _, errors, _ = _ensure(manager)
        # Bounded by the response poll interval, not by a hang.
        assert perf_counter() - start < 10
        assert ok is False
        assert errors == ['The model loading process died unexpectedly.']
        assert manager.process is None


# --- caption round-trip -------------------------------------------------------------


class TestCaption:

    def test_round_trips_the_payload(self, manager):
        _ensure(manager)
        logs = []
        caption, console = manager.caption(
            {'path': '/x/a.png', 'tags': ['a'], 'description': 'd'},
            log=logs.append)
        assert caption == 'caption of /x/a.png'
        assert console == 'console of /x/a.png'
        assert logs == []

    def test_caption_error_is_raised(self, manager):
        _ensure(manager)
        manager.process.error_caption = 'the caption blew up'
        with pytest.raises(RuntimeError, match='the caption blew up'):
            manager.caption({'path': '/x/a.png', 'tags': [],
                             'description': ''}, log=lambda text: None)

    def test_a_dead_worker_raises(self, manager):
        _ensure(manager)
        process = manager.process
        process.terminate()
        process.join(timeout=5)
        with pytest.raises(RuntimeError, match='died unexpectedly'):
            manager.caption({'path': '/x/a.png', 'tags': [],
                             'description': ''}, log=lambda text: None)


# --- cancel / shutdown ----------------------------------------------------------------


class TestCancelAndShutdown:

    def test_cancel_terminates_the_worker_and_clears_the_state(
            self, manager):
        _ensure(manager)
        process = manager.process
        manager.cancel()
        assert manager.cancel_event.is_set()
        assert process._stop.is_set()
        assert manager.process is None
        assert manager.current_signature is None

    def test_shutdown_requests_a_polite_exit(self, manager):
        _ensure(manager)
        process = manager.process
        manager.shutdown()
        assert ('shutdown',) in process.received
        assert not process.is_alive()
        assert manager.process is None
        assert manager.current_signature is None

    def test_shutdown_with_no_worker_is_a_noop(self, manager):
        manager.shutdown()
        assert manager.process is None

    def test_cancel_with_no_worker_is_a_noop(self, manager):
        manager.cancel()
        assert manager.process is None
