# auto_captioning/model_worker.py
import signal
import sys
import traceback
from pathlib import Path


class _QueueWriter:
    """Redirects stdout/stderr into the response queue as log messages."""
    def __init__(self, queue):
        self._queue = queue

    def write(self, text):
        if text:
            self._queue.put(('log', text))

    def flush(self):
        pass

    def isatty(self):
        return False


def _handle_sigterm(signum, frame):
    """SIGTERM becomes a clean exit.

    `ModelSubprocessManager.cancel()` (and a failed polite shutdown)
    terminates the worker process; backends that own a child process (the
    llama-server backend) must tear the child down with the worker, so the
    signal is turned into a `SystemExit`: the `finally` block of
    `run_worker` runs the model's cleanup and queues the final message.
    """
    raise SystemExit(0)


def run_worker(request_q, response_q, caption_settings,
               models_directory_path, tag_separator, cancel_event):
    # Redirect output FIRST so model-load logs are captured too.
    sys.stdout = _QueueWriter(response_q)
    sys.stderr = _QueueWriter(response_q)
    try:
        signal.signal(signal.SIGTERM, _handle_sigterm)
    except ValueError:
        pass  # Not the main thread — best effort.
    # The model is referenced in the `finally` (child-process cleanup), so
    # it must exist even when the try block fails before the assignment.
    model = None
    try:
        from auto_captioning.models_list import get_model_class
        from auto_captioning.worker_context import WorkerContext
        from utils.image import Image

        ctx = WorkerContext(models_directory_path, tag_separator, cancel_event)
        model_class = get_model_class(caption_settings['model_id'])
        # Suppress noisy transformers logging, but only if `transformers` was
        # actually imported by the model class. The non-transformers backends
        # (e.g. the WD Tagger) must not pull in `transformers` at all, so the
        # suppression is conditional rather than an unconditional import (it was
        # previously done in `run_gui.py` at app startup).
        if 'transformers' in sys.modules:
            import transformers
            transformers.logging.set_verbosity_error()
        model = model_class(worker_context=ctx,
                            caption_settings=caption_settings)

        error_message = model.get_error_message()
        if error_message:
            response_q.put(('load_error', error_message))
            return

        model.load_processor_and_model()
        response_q.put(('loaded',))

        while True:
            request = request_q.get()
            if request is None or request[0] == 'shutdown':
                break
            elif request[0] == 'update-settings':
                caption_settings, tag_separator = request[1], request[2]
                ctx.tag_separator = tag_separator
                model.update_caption_settings(caption_settings)
            elif request[0] == 'caption':
                data = request[1]
                try:
                    image = Image(
                        path=Path(data['path']),
                        dimensions=data.get('dimensions'),
                        tags=list(data.get('tags', [])),
                        description=data.get('description', ''))
                    prompt = model.get_image_prompt(image)
                    model_inputs = model.get_model_inputs(prompt, image)
                    caption, console_output = model.generate_caption(
                        model_inputs, prompt)
                    del model_inputs
                    response_q.put(('caption', caption, console_output))
                except Exception as exception:
                    response_q.put(
                        ('caption_error', f'{data.get("path")}: {exception}'))
    except Exception:
        response_q.put(('fatal', traceback.format_exc()))
    finally:
        # Backends that own a child process (the llama-server backend) tear
        # it down here, so the child never outlives the worker. This runs
        # for the polite shutdown and for the SIGTERM path (the handler's
        # SystemExit passes through the `except Exception` and reaches this
        # block). A worker killed by SIGKILL cannot run it — see AGENTS.md.
        if model is not None:
            cleanup = getattr(model, 'cleanup', None)
            if cleanup is not None:
                try:
                    cleanup()
                except Exception:
                    pass
        response_q.put(('exiting',))
