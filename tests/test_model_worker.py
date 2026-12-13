"""
`run_worker` (the worker-process entry point, `auto_captioning/model_worker.py`)
against fake queues and a fake model class: the request loop, the
load-error and fatal paths, the caption round-trip, the settings update,
and the teardown wiring. The teardown wiring is what keeps a backend that
owns a child process (the llama-server backend) from orphaning it: the
model's `cleanup` runs in the `finally` for every exit path, and the
SIGTERM handler (installed by `run_worker`, fired by
`ModelSubprocessManager.cancel()`'s terminate) turns a terminate into
that clean exit. The real spawned-process protocol is covered by
`test_subprocess_manager.py` (fake process, real queues).
"""
import multiprocessing as mp
import os
import queue
import signal
import sys
import types

import pytest

from auto_captioning.model_worker import _handle_sigterm, run_worker


def _settings():
    return {'model_id': 'owner/fake-model', 'prompt': '',
            'remove_tag_separators': False}


@pytest.fixture
def fake_models(monkeypatch):
    """A fake model class + a fake `models_list` module, tracking instances."""
    instances = []

    class FakeModel:
        error_message = None
        fail_caption = False
        fail_cleanup = False

        def __init__(self, worker_context, caption_settings):
            self.context = worker_context
            self.caption_settings = caption_settings
            self.cleaned_up = False
            instances.append(self)

        def get_error_message(self):
            return self.error_message

        def load_processor_and_model(self):
            pass

        def get_image_prompt(self, image):
            return 'the prompt'

        def get_model_inputs(self, prompt, image):
            return {'messages': []}

        def generate_caption(self, model_inputs, prompt):
            if type(self).fail_caption:
                raise RuntimeError('generation failed')
            return 'a caption', 'console output'

        def update_caption_settings(self, caption_settings):
            self.caption_settings = caption_settings

        def cleanup(self):
            if type(self).fail_cleanup:
                raise OSError('cleanup failed')
            self.cleaned_up = True

    # A model class without a `cleanup` method (the in-process backends):
    # the worker must still exit cleanly.
    class ModelWithoutCleanup(FakeModel):
        cleanup = None

    module = types.ModuleType('auto_captioning.models_list')
    module.get_model_class = lambda model_id: FakeModel
    monkeypatch.setitem(sys.modules, 'auto_captioning.models_list', module)
    return types.SimpleNamespace(instances=instances, FakeModel=FakeModel,
                                 ModelWithoutCleanup=ModelWithoutCleanup,
                                 module=module)


def _run_worker(requests, caption_settings=None, models_directory_path=None):
    """Drive `run_worker` synchronously (all requests pre-queued).

    Returns `(responses, exit_code)` — `exit_code` is the `SystemExit`
    code if the worker exited via the SIGTERM path, else `None`. The
    worker replaces `sys.stdout`/`stderr` and installs a SIGTERM
    handler; both are restored here so the test process is unaffected.
    """
    request_q = queue.Queue()
    response_q = queue.Queue()
    for request in requests:
        request_q.put(request)
    stdout, stderr = sys.stdout, sys.stderr
    old_handler = signal.getsignal(signal.SIGTERM)
    exit_code = None
    try:
        run_worker(request_q, response_q,
                   caption_settings if caption_settings is not None
                   else _settings(),
                   models_directory_path, ', ', mp.Event())
    except SystemExit as exception:
        exit_code = exception.code
    finally:
        sys.stdout, sys.stderr = stdout, stderr
        signal.signal(signal.SIGTERM, old_handler)
    responses = []
    while not response_q.empty():
        responses.append(response_q.get())
    return responses, exit_code


# --- The happy path ------------------------------------------------------------------


def test_it_loads_and_exits_on_shutdown(fake_models):
    responses, exit_code = _run_worker([('shutdown',)])
    assert exit_code is None
    assert ('loaded',) in responses
    assert responses[-1] == ('exiting',)
    # The model's cleanup runs on the polite exit.
    assert fake_models.instances[0].cleaned_up is True


def test_it_round_trips_a_caption(fake_models):
    responses, _ = _run_worker([
        ('caption', {'path': '/tmp/fake.png', 'tags': ['a'],
                     'description': ''}),
        ('shutdown',)])
    assert ('caption', 'a caption', 'console output') in responses
    assert ('exiting',) in responses
    model = fake_models.instances[0]
    # The prompt went through the model's prompt pipeline.
    assert model.context.tag_separator == ', '


def test_it_applies_the_update_settings_request(fake_models):
    new_settings = {**_settings(), 'prompt': 'the new prompt'}
    responses, _ = _run_worker([('update-settings', new_settings, '; '),
                                ('shutdown',)])
    assert ('loaded',) in responses
    model = fake_models.instances[0]
    assert model.caption_settings is new_settings
    assert model.context.tag_separator == '; '


# --- The error paths -------------------------------------------------------------------


def test_a_load_error_is_reported_and_the_model_is_still_torn_down(fake_models):
    fake_models.FakeModel.error_message = 'No llama-server binary found.'
    responses, _ = _run_worker([('shutdown',)])
    assert ('load_error', 'No llama-server binary found.') in responses
    assert ('loaded',) not in responses
    # The `finally` runs even on the early return, so a backend that
    # already started its child process tears it down.
    assert fake_models.instances[0].cleaned_up is True


def test_a_caption_failure_is_reported_per_image(fake_models):
    fake_models.FakeModel.fail_caption = True
    responses, _ = _run_worker([
        ('caption', {'path': '/tmp/fake.png'}), ('shutdown',)])
    caption_errors = [r for r in responses if r[0] == 'caption_error']
    assert len(caption_errors) == 1
    assert '/tmp/fake.png' in caption_errors[0][1]
    assert 'generation failed' in caption_errors[0][1]
    assert ('exiting',) in responses


def test_a_load_failure_is_reported_as_fatal(fake_models):
    def raiser(model_id):
        raise ValueError('boom')

    fake_models.module.get_model_class = raiser
    responses, _ = _run_worker([('shutdown',)])
    fatals = [r for r in responses if r[0] == 'fatal']
    assert len(fatals) == 1
    assert 'boom' in fatals[0][1]
    assert ('exiting',) in responses


def test_a_failing_cleanup_does_not_block_the_exit(fake_models):
    fake_models.FakeModel.fail_cleanup = True
    responses, _ = _run_worker([('shutdown',)])
    assert ('loaded',) in responses
    assert responses[-1] == ('exiting',)


def test_a_model_without_cleanup_exits_cleanly(fake_models):
    fake_models.module.get_model_class = \
        lambda model_id: fake_models.ModelWithoutCleanup
    responses, _ = _run_worker([('shutdown',)])
    assert ('loaded',) in responses
    assert responses[-1] == ('exiting',)


# --- The SIGTERM path -------------------------------------------------------------------


def test_the_sigterm_handler_becomes_a_system_exit():
    with pytest.raises(SystemExit):
        _handle_sigterm(signal.SIGTERM, None)


def test_sigterm_during_a_caption_runs_the_cleanup_and_exits(fake_models):
    # The manager's cancel terminates the worker; the handler turns that
    # into a clean exit, so a backend that owns a child process (the
    # llama-server backend) tears it down with the worker.
    def killing_generate(self, model_inputs, prompt):
        os.kill(os.getpid(), signal.SIGTERM)
        return 'unreachable', ''

    fake_models.FakeModel.generate_caption = killing_generate
    responses, exit_code = _run_worker([
        ('caption', {'path': '/tmp/fake.png'}), ('shutdown',)])
    assert exit_code == 0
    kinds = [response[0] for response in responses]
    # The in-flight caption is abandoned (its result is discarded); the
    # worker exits cleanly through the `finally`.
    assert 'caption' not in kinds
    assert 'exiting' in kinds
    assert fake_models.instances[0].cleaned_up is True
