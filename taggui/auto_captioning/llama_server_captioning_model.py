"""
The llama-server captioning backend: runs a GGUF vision model in a
`llama-server` subprocess and talks to it over loopback HTTP
(`/v1/chat/completions`). All three llama.cpp captioning models (Gemma 4,
Qwen 3.8, Qwen4) run through this backend — the server binary exposes
every flag they need (the image-token budget, per-request thinking
control — chat-template variables or a top-level `reasoning_effort` body
field, see `get_thinking_fields`, ...).

The repo's worker-subprocess architecture absorbs the server without
changes to `ModelSubprocessManager` or `CaptioningThread`: the model
classes run inside the worker and talk HTTP to the server it starts. This
module imports no heavy libraries (the server binary is a separate
process — the lazy-startup invariant, see `auto_captioning/models_list.py`),
and its one heavy dependency (`huggingface_hub`, download path only) is
imported inside the download function.

The model files must sit with the n-gram table as the model's second
shard for Qwen4-style models (see `ensure_second_shard`); llama.cpp loads
the sibling shard automatically. The token embedding and the n-gram table
are assigned to the CPU/SSD automatically whatever the GPU-layer offload
is — no tensor override is needed.

The `device` captioning setting is not honored here (the server picks its
device itself; the GPU-layers slider is the offload control for this
backend).

The server listens on loopback with a random per-startup API key: every
request carries it as a Bearer token and the start-up console line masks
it. The binary is resolved in this order: the `llama_server_path`
setting, the managed `bin/llama.cpp` folder (`install.py` downloads it —
searched through the repo-root `llama_runtime` module, loaded by file
location), then the PATH; the build number is verified against the
minimum (when Qwen4 support landed) before the server is launched. The
server dies with the worker even when the worker is killed: Linux via
`PR_SET_PDEATHSIG`, Windows via a kill-on-close job object (best effort,
unverified on a real machine); macOS has neither (see AGENTS.md).
"""
import ctypes
import json
import os
import platform
import secrets
import shutil
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from functools import lru_cache
from pathlib import Path
from types import ModuleType

from auto_captioning.auto_captioning_model import AutoCaptioningModel
from auto_captioning.image_utils import build_caption_messages
from auto_captioning.llama_settings import (DEFAULT_LLAMA_SETTINGS,
                                            KV_CACHE_TYPE_NAMES,
                                            build_template_variables,
                                            get_llama_settings,
                                            get_reasoning_efforts,
                                            split_thinking_block)
from auto_captioning.settings_group import LLAMA_GROUPS, SettingGroup
from auto_captioning.worker_context import WorkerContext
from utils.image import Image
from utils.settings import get_settings

# How long the server may take to load the model before it is considered
# failed. The first cold load reads the model file from disk and maps the
# (much larger) n-gram table; a generous bound keeps slow disks working.
_LOAD_TIMEOUT_SECONDS = 600
# How often the readiness poll checks `/health`.
_READY_POLL_INTERVAL = 0.5
# Per-caption request timeout: a full generation (thinking + caption, up
# to `max_new_tokens`) on a busy machine can take minutes.
_REQUEST_TIMEOUT_SECONDS = 900

# --- Windows: the kill-on-close job object ------------------------------------------
#
# Windows has no `PR_SET_PDEATHSIG` equivalent, so a worker killed without
# running its cleanup would orphan the server holding the model's memory.
# A job object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` closes that hole:
# when the last handle to the job closes — the worker holds the only one —
# the kernel terminates every process in the job. The constants and struct
# fields are verified against the Win32 headers (mingw-w64 `winnt.h`):
# `JobObjectExtendedLimitInformation` is info class 9 and
# `JOBOBJECT_EXTENDED_LIMIT_INFORMATION` is 144 bytes on x64.

#: Kill every process in the job when the job's last handle closes.
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
#: The `SetInformationJobObject` info class for the extended limit struct.
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9


class _JobObjectBasicLimitInformation(ctypes.Structure):
    """`JOBOBJECT_BASIC_LIMIT_INFORMATION` (Win32) — ctypes computes the
    field offsets (they match the documented win-x64 layout). The DWORD
    fields are `c_uint`, not `c_ulong`: Win32 DWORD is `unsigned int`
    (4 bytes on Windows *and* Linux), while `unsigned long` is 8 bytes on
    Linux (LP64) — `c_ulong` would break the layout there."""

    _fields_ = [
        ('PerProcessUserTimeLimit', ctypes.c_longlong),
        ('PerJobUserTimeLimit', ctypes.c_longlong),
        ('LimitFlags', ctypes.c_uint),
        ('MinimumWorkingSetSize', ctypes.c_size_t),
        ('MaximumWorkingSetSize', ctypes.c_size_t),
        ('ActiveProcessLimit', ctypes.c_uint),
        ('Affinity', ctypes.c_ulonglong),
        ('PriorityClass', ctypes.c_uint),
        ('SchedulingClass', ctypes.c_uint),
    ]


class _IoCounters(ctypes.Structure):
    """`IO_COUNTERS` (Win32) — six 64-bit counters."""

    _fields_ = [(name, ctypes.c_ulonglong) for name in (
        'ReadOperationCount', 'WriteOperationCount', 'OtherOperationCount',
        'ReadTransferCount', 'WriteTransferCount', 'OtherTransferCount')]


class _JobObjectExtendedLimitInformation(ctypes.Structure):
    """`JOBOBJECT_EXTENDED_LIMIT_INFORMATION` (Win32)."""

    _fields_ = [
        ('BasicLimitInformation', _JobObjectBasicLimitInformation),
        ('IoInfo', _IoCounters),
        ('ProcessMemoryLimit', ctypes.c_size_t),
        ('JobMemoryLimit', ctypes.c_size_t),
        ('PeakProcessMemoryUsed', ctypes.c_size_t),
        ('PeakJobMemoryUsed', ctypes.c_size_t),
    ]


def get_default_models_directory() -> Path:
    """The platform-appropriate default directory for downloaded GGUF model
    files — a sibling of the database's default location
    (see `models/image_storage.get_default_database_path`)."""
    if platform.system() == 'Windows':
        local_app_data = os.environ.get('LOCALAPPDATA')
        if local_app_data:
            base_path = Path(local_app_data)
        else:
            base_path = Path.home() / 'AppData' / 'Local'
        return base_path / 'TagGUI-Describe' / 'models'
    if platform.system() == 'Darwin':
        return (Path.home() / 'Library' / 'Application Support'
                / 'TagGUI-Describe' / 'models')
    # Linux and other Unix systems.
    data_home = os.environ.get('XDG_DATA_HOME')
    if data_home:
        base_path = Path(data_home)
    else:
        base_path = Path.home() / '.local' / 'share'
    return base_path / 'taggui-describe' / 'models'


def find_free_port() -> int:
    """A loopback port the OS reports as free.

    There is a small race between the probe and the server binding it; the
    server's load failure surfaces as a load error if it loses the race.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


def resolve_server_binary(configured_path: str,
                          runtime: ModuleType | None = None,
                          ) -> tuple[str | None, str | None]:
    """The llama-server binary to run, and a problem message if there is none.

    Resolution order: the `llama_server_path` setting (a full binary path)
    wins when set; otherwise the app's managed binaries under
    `bin/llama.cpp/` (`install.py` downloads them — searched through the
    repo-root `llama_runtime` module when one is passed); otherwise
    `llama-server` is looked up on the PATH. The message is user-facing (it
    is shown in the Auto-Captioner console as the load error), so it names
    every way to fix it.
    """
    configured_path = (configured_path or '').strip()
    if configured_path:
        path = Path(configured_path).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path), None
        return None, (
            f'The llama-server binary at "{configured_path}" was not found '
            'or is not executable. Check the "llama-server binary path" '
            'setting (Settings dialog).')
    if runtime is not None:
        managed, _managed_problem = runtime.find_server_binary('')
        if managed is not None:
            return str(managed), None
    found = shutil.which('llama-server')
    if found:
        return found, None
    return None, (
        'No llama-server binary found. The llama.cpp captioning models '
        'run through llama-server: run install.py (the repo root) to '
        'download the pinned llama.cpp build, or put a llama.cpp build '
        'from December 2026 or newer (that is when Qwen4 support landed) '
        'on your PATH, or set the binary path in the Settings dialog '
        '("llama-server binary path").')


@lru_cache(maxsize=1)
def _load_llama_runtime() -> ModuleType | None:
    """The repo-root `llama_runtime` module, or None when it cannot load.

    Loaded by file location: the repo root is not on the app's `sys.path`
    (the app runs from `taggui/`), and the module is stdlib-only (no Qt, no
    heavy dependencies — the lazy-startup invariant). None when the file is
    missing (e.g. a PyInstaller bundle has no repo root) or fails to load;
    callers degrade gracefully. Cached — the file never changes during a
    run; tests clear the cache with `_load_llama_runtime.cache_clear()`.
    """
    try:
        import importlib.util
        path = Path(__file__).resolve().parents[2] / 'llama_runtime.py'
        if not path.is_file():
            return None
        spec = importlib.util.spec_from_file_location('llama_runtime', path)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    except Exception:
        return None


def check_server_build(binary_path: str) -> int | None:
    """Verify the server binary's build number before launching it.

    `llama_runtime.check_version` runs `--version` and enforces the minimum
    build (Qwen4 support); an old or unparseable binary raises an
    actionable error naming install.py. Returns the build number. When the
    runtime module is unavailable the check is skipped with a note — the
    server's own load failure is the fallback.
    """
    runtime = _load_llama_runtime()
    if runtime is None:
        print('Note: the llama-server build version could not be checked '
              '(llama_runtime.py was not found) — continuing anyway.')
        return None
    build = runtime.check_version(Path(binary_path))
    print(f'llama-server build b{build} verified (minimum supported: '
          f'b{runtime.MINIMUM_BUILD}).')
    return build


def _set_parent_death_signal():
    """`preexec_fn` for the server process: die with the worker (Linux).

    `PR_SET_PDEATHSIG` makes the kernel send SIGTERM to the child when the
    thread that created it dies — including when the worker is killed
    (SIGKILL via the manager's shutdown escalation, or the OOM killer) and
    cannot run its own cleanup, which would otherwise orphan the server
    holding the model's memory. macOS and Windows have no equivalent; there
    the worker's SIGTERM handler and the explicit cleanup cover the graceful
    paths, and a killed worker can orphan the server (see AGENTS.md).
    Best effort: if the call fails, the graceful paths still apply.
    """
    if platform.system() != 'Linux':
        return
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong,
                               ctypes.c_ulong, ctypes.c_ulong]
        libc.prctl.restype = ctypes.c_int
        # PR_SET_PDEATHSIG = 1; arg2 is the signal sent to the child.
        libc.prctl(1, signal.SIGTERM, 0, 0, 0)
    except Exception:
        pass


def _create_kill_on_close_job():
    """A Windows job object that kills its processes when its last handle
    closes; None on failure or off Windows.

    `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` makes the kernel terminate every
    process in the job when the job handle closes. The caller keeps the
    handle open for the worker's lifetime, so the worker's death — any
    kind, including SIGKILL — tears the server down with it.
    """
    if platform.system() != 'Windows':
        return None
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p,
                                              ctypes.c_wchar_p]
        kernel32.CreateJobObjectW.restype = ctypes.c_void_p
        kernel32.SetInformationJobObject.argtypes = [ctypes.c_void_p,
                                                    ctypes.c_ulong,
                                                    ctypes.c_void_p,
                                                    ctypes.c_ulong]
        kernel32.SetInformationJobObject.restype = ctypes.c_int
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_int
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        limits = _JobObjectExtendedLimitInformation()
        limits.BasicLimitInformation.LimitFlags = \
            _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel32.SetInformationJobObject(
                job, _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                ctypes.byref(limits),
                ctypes.sizeof(_JobObjectExtendedLimitInformation)):
            kernel32.CloseHandle(job)
            return None
        return job
    except Exception:
        return None


def _link_second_shard(target: Path, ngram_path: Path) -> None:
    """Create the shard link at `target`, pointing at `ngram_path`.

    A symlink wherever the process may create one; a hard link where it
    may not — Windows requires `SeCreateSymbolicLinkPrivilege` for
    symlinks (an elevated prompt, or Developer Mode enabled), and a
    standard user without it gets `OSError` (WinError 1314) instead of a
    link, after the tens-of-GB download has already completed. A hard link
    needs no privilege and no extra disk, and always works here: the model
    file and the table both live under the models directory (one volume).
    """
    try:
        target.symlink_to(ngram_path.resolve())
        return
    except OSError:
        pass
    try:
        os.link(ngram_path.resolve(), target)
    except OSError as error:
        raise RuntimeError(
            f'Could not link the n-gram table as "{target}" '
            f'({ngram_path}): {error}. Symlinks on Windows need Developer '
            'Mode or an elevated prompt, and hard links need both files on '
            'one volume — or rename/link the table next to the model file '
            'by hand (the LM Studio flow) and run again.') from error


def ensure_second_shard(model_path: Path, ngram_path: Path,
                        second_shard_name: str) -> Path:
    """Make the n-gram table available as the model's second GGUF shard.

    llama.cpp's Qwen4 layout expects the n-gram embedding table as the
    model file's second shard (`...-00001-of-00002.gguf` with
    `...-00002-of-00002.gguf` next to it); loading the first file loads
    the sibling automatically. The Hub keeps the table under `ngram/` under
    its own name, so it is linked — not copied, the table is tens of GB —
    next to the model under the shard name (see `_link_second_shard`: a
    symlink where allowed, a hard link where Windows denies the symlink
    privilege). Idempotent: a placed real file at the target is left alone
    (the LM Studio flow places one by hand); a broken symlink (an
    interrupted run) and a link pointing at a *different* table (the size
    choice changed after a first download) are replaced.

    A hard link is indistinguishable from a placed real file by name, so
    the two are told apart by their link counts: a link shares its inode
    with the table it points at and carries a second link, while a placed
    file (renamed or copied by hand) has exactly one. A link to the current
    table is kept; a link to an older table choice is replaced — unlinking
    the target never removes the table itself (the table file keeps its own
    link).
    """
    target = model_path.parent / second_shard_name
    if target.is_symlink():
        # `resolve()` works for a missing target too (a broken symlink),
        # so both cases fall out of the comparison.
        if target.resolve() != ngram_path.resolve():
            target.unlink()
            _link_second_shard(target, ngram_path)
        return target
    if target.exists():
        if os.path.samefile(target, ngram_path):
            # An earlier run's hard link already serves the wanted table
            # (made without the symlink privilege) — nothing to do.
            return target
        if target.stat().st_nlink >= 2:
            # A link an earlier run made to an older table choice — the
            # choice changed; replace it (the old table keeps its own
            # link, so nothing is lost).
            target.unlink()
            _link_second_shard(target, ngram_path)
        # A single-link real file: placed by hand (the LM Studio flow) —
        # never touched.
        return target
    _link_second_shard(target, ngram_path)
    return target


def build_server_args(model_path: str, mmproj_path: str | None, port: int,
                      llama_settings: dict, image_min_tokens: int | None,
                      image_max_tokens: int | None,
                      vision_ubatch: int | None = None,
                      api_key: str | None = None) -> list[str]:
    """The `llama-server` command-line arguments for the current settings.

    Pure function (testable). The KV cache type names map to the server's
    `--cache-type-k`/`--cache-type-v` values (lowercased); the GPU-layer
    setting's −1 "All" maps to the server's `all`. Flash attention is always
    on (the quantized KV cache types require it). The thinking settings are
    deliberately NOT here: they are per-request body fields (see
    `get_thinking_fields`), so changing them does not restart the server.
    The image-token flags are passed individually when the model class sets
    them (the base declares none; `None` → omitted — the server reads the
    mmproj metadata defaults for that value). A non-causal-vision model
    (Gemma 4) passes `vision_ubatch` as `--ubatch-size` so the server does
    not cap the image budget to the default n_ubatch. The API key (when set)
    is passed as `--api-key` — the flag is verified against the pinned
    build's `--help`.
    """
    kv_cache_type = llama_settings.get('kv_cache_type')
    if kv_cache_type not in KV_CACHE_TYPE_NAMES:
        kv_cache_type = DEFAULT_LLAMA_SETTINGS['kv_cache_type']
    n_gpu_layers = int(llama_settings.get(
        'n_gpu_layers', DEFAULT_LLAMA_SETTINGS['n_gpu_layers']))
    gpu_layers_arg = 'all' if n_gpu_layers == -1 else str(n_gpu_layers)
    args = ['--model', str(model_path)]
    if mmproj_path:
        args += ['--mmproj', str(mmproj_path)]
    args += [
        '--host', '127.0.0.1',
        '--port', str(port),
        '--jinja',
        '--gpu-layers', gpu_layers_arg,
        '--ctx-size', str(int(llama_settings.get(
            'n_ctx', DEFAULT_LLAMA_SETTINGS['n_ctx']))),
        '--cache-type-k', kv_cache_type.lower(),
        '--cache-type-v', kv_cache_type.lower(),
        '--flash-attn', 'on',
    ]
    # Each flag is passed independently when the model sets it — a model
    # may set only the max (the common case: the ceiling keeps large
    # images at full detail, the floor stays at the server default).
    if image_min_tokens is not None:
        args += ['--image-min-tokens', str(image_min_tokens)]
    if image_max_tokens is not None:
        args += ['--image-max-tokens', str(image_max_tokens)]
    # Non-causal vision (Gemma 4): raise the ubatch to the image budget so
    # the server does not cap it (it caps the budget to n_ubatch otherwise).
    if vision_ubatch is not None:
        args += ['--ubatch-size', str(vision_ubatch)]
    if api_key:
        args += ['--api-key', api_key]
    return args


def mask_api_key(args: list[str]) -> list[str]:
    """A copy of the server arguments with the API key value replaced —
    the start-up console line must not print the key. (The key is also on
    the process command line, which the loopback-only bind reduces but does
    not eliminate; the console is the log that persists.)"""
    masked = list(args)
    for index, arg in enumerate(masked):
        if arg == '--api-key' and index + 1 < len(masked):
            masked[index + 1] = '****'
    return masked


def split_server_response(response: dict, thinking_end_token: str | None,
                          enable_thinking: bool) -> tuple[str, str, str]:
    """`(thinking, caption, note)` from a `/v1/chat/completions` response.

    The server extracts the model's thinking block into
    `message.reasoning_content` when its reasoning parser recognizes the
    template; otherwise the raw content contains the block and it is split
    at the block's end token (`split_thinking_block`). The notes: an empty
    caption with thinking on means the generation was likely cut off; a
    missing end token means the saved caption may contain reasoning text.
    """
    choice = response['choices'][0]
    message = choice.get('message') or {}
    raw = (message.get('content') or '').strip()
    reasoning = (message.get('reasoning_content') or '').strip()
    if reasoning:
        thinking, caption = reasoning, raw
    else:
        thinking, caption = split_thinking_block(raw, thinking_end_token)
    note = ''
    if enable_thinking and thinking_end_token:
        if not caption:
            note = ('No caption text was found after the thinking '
                    'block — the generation was likely cut off, so '
                    'nothing was saved.')
        elif not reasoning and thinking_end_token not in raw:
            note = ('The thinking block was never closed — if the '
                    'generation was cut off inside it, the saved '
                    'caption may contain reasoning text.')
    return thinking, caption, note


class LlamaServerCaptioningModel(AutoCaptioningModel):
    """Base for captioning models run through a `llama-server` subprocess.

    The model class hooks (repo id, model / vision / n-gram file names,
    the thinking token, the effort support) are what a concrete model
    overrides; the loading path is the server lifecycle + HTTP. The load
    settings (`n_ctx`, `n_gpu_layers`, `kv_cache_type`) are server flags:
    changing them restarts the worker through
    `model_subprocess_manager._config_signature` (which already covers
    them). The thinking control is per-request (`get_thinking_fields`):
    chat-template variables by default, or a model-specific body field.
    """

    # Whether the model's chat template takes a `reasoning_effort`
    # variable (the Qwen templates do).
    supports_reasoning_effort = False

    # The token that ends the model's thinking block in the raw completion
    # (`None` for models without a thinking block). Never used as a
    # generation stop sequence — the model must continue and write the
    # answer after it; it is only a post-hoc split point.
    thinking_end_token: str | None = None

    # The image-token budget (`--image-min-tokens`/`--image-max-tokens`) is
    # deliberately not declared here — a model that needs a ceiling sets it
    # (Qwen4, Qwen 3.8 and Gemma 4 all set a max), and the start-up call
    # resolves each value with `getattr`. A model without one runs with the
    # server's mmproj metadata defaults (the old in-process behavior).

    # Whether this model's vision encoder is non-causal (Gemma 4's gemma4v
    # projector). Non-causal vision processes the image in one ubatch, so
    # the server caps the image budget to n_ubatch (default 512) unless the
    # backend passes `--ubatch-size` = the budget. Causal vision (the Qwen
    # models) needs no such override.
    non_causal_vision = False

    def __init__(self,
                  worker_context: WorkerContext,
                  caption_settings: dict):
        super().__init__(worker_context, caption_settings)
        generation_params = caption_settings['generation_parameters']
        self.max_tokens = generation_params['max_new_tokens']
        self.temperature = generation_params['temperature']
        self.top_k = generation_params['top_k']
        self.top_p = generation_params['top_p']
        self.repeat_penalty = generation_params['repetition_penalty']
        self.seed = caption_settings['seed']
        self.llama_settings = get_llama_settings(caption_settings)
        self.enable_thinking = self.llama_settings['enable_thinking']
        self.server_process: subprocess.Popen | None = None
        self.server_url: str | None = None
        # The per-startup API key, generated in `load_processor_and_model`
        # (empty until the server is started).
        self.api_key = ''
        # The kill-on-close job handle (Windows), kept open for the worker's
        # lifetime — `cleanup()` deliberately never closes it (see
        # `_assign_server_to_job`).
        self._job_handle: int | None = None

    @classmethod
    def get_setting_groups(cls) -> set[SettingGroup]:
        # TODO configure these groups.
        return LLAMA_GROUPS

    def update_caption_settings(self, caption_settings: dict):
        super().update_caption_settings(caption_settings)
        generation_params = caption_settings['generation_parameters']
        self.max_tokens = generation_params['max_new_tokens']
        self.temperature = generation_params['temperature']
        self.top_k = generation_params['top_k']
        self.top_p = generation_params['top_p']
        self.repeat_penalty = generation_params['repetition_penalty']
        self.seed = caption_settings['seed']
        # The thinking control is per-request here (see
        # `get_thinking_fields`), so it applies to the next caption
        # without a restart. The load settings are server flags: changing
        # them restarts the worker through `_config_signature` (a fresh
        # worker spawns a fresh server).
        self.llama_settings = get_llama_settings(caption_settings)
        self.enable_thinking = self.llama_settings['enable_thinking']

    # --- Model class hooks (overridden per model) ------------------------------

    @staticmethod
    def get_model_repo_id() -> str:
        raise NotImplementedError("The model repo id must be overidden in a child class")

    @staticmethod
    def get_model_file_name() -> str:
        raise NotImplementedError("The model file must be overidden in a child class")

    @staticmethod
    def get_vision_file_name() -> str:
        raise NotImplementedError("The vision file must be overidden in a child class")

    @staticmethod
    def get_ngram_file_name() -> str | None:
        """The n-gram table's repo path, or `None` for a model without one.

        A model whose table depends on a setting overrides this as an
        instance method (reading the setting from `self`) — Qwen4's
        Q8_0/BF16 size choice is one."""
        return None

    @staticmethod
    def get_second_shard_file_name() -> str | None:
        """The file name the n-gram table is linked as next to the model
        (the model's second shard), or `None` when there is no n-gram table."""
        return None

    def get_error_message(self) -> str | None:
        _server_path, problem = self._resolve_server_binary()
        return problem

    # --- Template variables (per request) --------------------------------------

    def get_template_variables(self) -> dict:
        """The chat-template variables sent with every request: thinking
        on/off and, for templates that take it, the reasoning effort.

        Conflict-safe: the effort is passed only while thinking is on (the
        Qwen 4 template raises on a conflicting combination), and validated
        against the model's accepted effort values (`get_reasoning_efforts`).
        """
        return build_template_variables(
            self.llama_settings, self.supports_reasoning_effort,
            get_reasoning_efforts(self.model_id))

    def get_thinking_fields(self) -> dict:
        """The thinking-control fields of the chat-completion body.

        The default sends the thinking settings as chat-template variables
        (`chat_template_kwargs`, see `get_template_variables`). A model
        whose control scheme differs — Qwen 4: a top-level `reasoning_effort`
        body field and no `enable_thinking` (the server's `--reasoning`
        auto-detection enables thinking for templates that support it, and
        the effort alone controls it, `off` meaning no thinking block) —
        overrides this."""
        return {'chat_template_kwargs': self.get_template_variables()}

    def thinking_enabled(self) -> bool:
        """Whether the model writes a thinking block — drives the console
        notes (an empty caption is only "likely a cut-off" when a block was
        expected). Models that control thinking some other way (Qwen 4: the
        effort value) override this."""
        return self.enable_thinking

    # --- Loading ----------------------------------------------------------------

    def _resolve_server_binary(self) -> tuple[str | None, str | None]:
        configured = get_settings().value(
            'llama_server_path', defaultValue='', type=str)
        return resolve_server_binary(configured,
                                     runtime=_load_llama_runtime())

    def _shard_file_names(self) -> tuple[str | None, str | None]:
        """The n-gram table's repo path and the file name it is linked as
        next to the model, validated as a pair.

        The two hooks are independent (both default to `None`), but a model
        with an n-gram table needs both: overriding only one would otherwise
        fail deep in the loading path with a `TypeError` (a file name is
        combined with a `Path`), so the mismatch is reported here with the
        hook names instead.
        """
        ngram_file_name = self.get_ngram_file_name()
        second_shard_file_name = self.get_second_shard_file_name()
        if bool(ngram_file_name) != bool(second_shard_file_name):
            raise RuntimeError(
                'The n-gram table hooks must be set together: '
                'get_ngram_file_name() and get_second_shard_file_name() '
                'each return None or a file name — a model with an n-gram '
                'table needs the name its table is linked as next to the '
                'model file.')
        return ngram_file_name, second_shard_file_name

    def _resolve_model_files(self) -> dict:
        """The model / mmproj / second-shard paths for the server arguments.

        Local mode (`models_directory_path` set): the files sit directly
        under it with the class's exact file names, the n-gram table already
        named as the model's second shard. Download mode: the files are
        fetched from the Hub into the app's models directory (a one-time
        download of several tens of GB for Qwen4), and the n-gram table is
        linked as the second shard.
        """
        models_directory_path = self.context.models_directory_path
        ngram_file_name, second_shard_file_name = self._shard_file_names()
        if models_directory_path:
            model_path = models_directory_path / self.get_model_file_name()
            if not model_path.is_file():
                raise RuntimeError(
                    f'The model file was not found: {model_path}')
            mmproj_path = models_directory_path / self.get_vision_file_name()
            if not mmproj_path.is_file():
                raise RuntimeError(
                    f'The vision (mmproj) file was not found: {mmproj_path}')
            paths = {'model': str(model_path), 'mmproj': str(mmproj_path)}
            if ngram_file_name:
                second_shard_path = (
                    models_directory_path / second_shard_file_name)
                if not second_shard_path.exists():
                    raise RuntimeError(
                        f'The n-gram table must sit next to the model as '
                        f'"{second_shard_file_name}" '
                        f'(the file the Hub keeps under "{ngram_file_name}"; '
                        f'rename or link it — see the model card). '
                        f'Expected: {second_shard_path}')
                paths['second_shard'] = str(second_shard_path)
            return paths
        return self._download_model_files()

    def _download_model_files(self) -> dict:
        # Lazy import: `huggingface_hub` is only needed for the download
        # path (the lazy-startup invariant).
        from huggingface_hub import snapshot_download

        repo_id = self.get_model_repo_id()
        ngram_file_name, second_shard_file_name = self._shard_file_names()
        file_names = [self.get_model_file_name(),
                      self.get_vision_file_name()]
        if ngram_file_name:
            file_names.append(ngram_file_name)
        local_dir = get_default_models_directory() / repo_id
        if ngram_file_name:
            # The table is memory-mapped from the SSD at runtime (one row
            # read per input token) — a slow or full disk degrades every
            # caption, so the warning precedes the download.
            print('Note: the n-gram table is a large download next to the '
                  'model (~22 GB at Q8_0, ~41 GB at BF16) — keep the models '
                  'directory on an SSD with enough free space.')
        print(f'Downloading {repo_id} (a one-time download of several '
              'tens of GB for vision models with an n-gram table)...')
        snapshot_download(repo_id=repo_id, allow_patterns=file_names,
                          local_dir=str(local_dir))
        paths = {
            'model': str(Path(local_dir) / self.get_model_file_name()),
            'mmproj': str(Path(local_dir) / self.get_vision_file_name()),
        }
        if ngram_file_name:
            ngram_path = Path(local_dir) / ngram_file_name
            # `snapshot_download` skips an `allow_patterns` entry that
            # matches nothing in the repository, so a wrong n-gram file
            # name would leave the table missing — linking it would create
            # a broken symlink and an obscure server load error instead of
            # this one.
            if not ngram_path.is_file():
                raise RuntimeError(
                    f'The n-gram table was not downloaded: "{repo_id}" has '
                    f'no file matching "{ngram_file_name}" (check the name '
                    f'against the repository). Expected: {ngram_path}')
            second_shard = ensure_second_shard(
                Path(paths['model']), ngram_path, second_shard_file_name)
            paths['second_shard'] = str(second_shard)
        return paths

    def get_vision_ubatch(self) -> int | None:
        """The `--ubatch-size` for this model, or None to pass none.

        A non-causal vision encoder (Gemma 4's gemma4v) processes the
        image in one ubatch, and the server caps the image budget to
        n_ubatch (default 512) unless the ubatch is raised to the budget —
        so the ubatch follows the budget. Causal vision (the Qwen models)
        needs no override. The budget is resolved with `getattr` like the
        rest of it: a non-causal model without one passes no ubatch."""
        image_max_tokens = getattr(self, 'image_max_tokens', None)
        if self.non_causal_vision and image_max_tokens is not None:
            return image_max_tokens
        return None

    def load_processor_and_model(self):
        print(f'Loading {self.model_id}...')
        server_path, problem = self._resolve_server_binary()
        if problem:
            # `get_error_message` runs before this in the worker, so the
            # problem is normally already reported; this is the guard for
            # any other call path.
            raise RuntimeError(problem)
        # The build must support the model (the minimum is when Qwen4
        # support landed) — verified before the server is launched, with
        # an actionable error otherwise.
        check_server_build(server_path)
        paths = self._resolve_model_files()
        port = find_free_port()
        # A random key per server start: the server binds loopback only, but
        # the key keeps other local processes from driving it.
        self.api_key = secrets.token_urlsafe(32)
        # The budget is model-specific: the base class declares none, so
        # resolve each value only if this model sets it (Qwen4/Qwen 3.8 and
        # Gemma 4 set the max; none sets a min). The ubatch follows the
        # budget for non-causal-vision models (see `get_vision_ubatch`).
        args = build_server_args(paths['model'], paths['mmproj'], port,
                                 self.llama_settings,
                                 getattr(self, 'image_min_tokens', None),
                                 getattr(self, 'image_max_tokens', None),
                                 vision_ubatch=self.get_vision_ubatch(),
                                 api_key=self.api_key)
        self.server_url = f'http://127.0.0.1:{port}'
        self._start_server(server_path, args)
        self._wait_until_ready()

    def _start_server(self, server_path: str, args: list[str]):
        print('Starting llama-server: '
              + ' '.join([server_path, *mask_api_key(args)]))
        # `preexec_fn` raises ValueError on Windows (Popen rejects it there),
        # so the parent-death signal is passed only on the platforms that
        # have it; Windows gets the kill-on-close job below instead. The
        # worker is single-threaded at this point (the pump thread starts
        # below), so the preexec_fn is safe here.
        popen_kwargs = {}
        if platform.system() != 'Windows':
            popen_kwargs['preexec_fn'] = _set_parent_death_signal
        self.server_process = subprocess.Popen(
            [server_path, *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            **popen_kwargs)
        # Windows: the server dies with the worker even if the worker is
        # killed without cleanup (see `_assign_server_to_job`). Best effort.
        self._assign_server_to_job()
        # The server's output is pumped into the worker's stdout, which the
        # worker redirects into the response queue — the model-load progress
        # and any server errors reach the Auto-Captioner console.
        threading.Thread(target=self._pump_server_output, daemon=True).start()

    def _assign_server_to_job(self):
        """Put the server process in a kill-on-close job (Windows).

        Best effort: every failure only prints a note, and the graceful
        cleanup paths still cover a normal shutdown. The process handle comes
        from `Popen._handle` (a CPython implementation detail — the public
        API has no accessor). The job handle is deliberately never closed:
        the job must outlive `cleanup()` so a worker killed mid-run still
        tears the server down. Unverified on a real Windows machine (the
        Phase 6 checklist covers it).
        """
        if platform.system() != 'Windows':
            return
        process = self.server_process
        handle = getattr(process, '_handle', None) if process else None
        if not handle:
            print('Note: the llama-server process handle could not be read — '
                  'the kill-on-close job was not assigned (a killed worker '
                  'may orphan the server).')
            return
        job = _create_kill_on_close_job()
        if job is None:
            print('Note: the kill-on-close job object could not be created — '
                  'a killed worker may orphan the llama-server.')
            return
        try:
            kernel32 = ctypes.windll.kernel32
            kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p,
                                                          ctypes.c_void_p]
            kernel32.AssignProcessToJobObject.restype = ctypes.c_int
            if not kernel32.AssignProcessToJobObject(job, handle):
                kernel32.CloseHandle(job)
                print('Note: the llama-server could not be assigned to the '
                      'kill-on-close job object — a killed worker may '
                      'orphan it.')
                return
        except Exception:
            print('Note: the llama-server could not be assigned to the '
                  'kill-on-close job object — a killed worker may orphan '
                  'it.')
            return
        self._job_handle = job

    def _pump_server_output(self):
        process = self.server_process
        if process is None or process.stdout is None:
            return
        try:
            for line in process.stdout:
                print(line.rstrip('\n'))
        except Exception:
            pass
        finally:
            try:
                process.stdout.close()
            except Exception:
                pass

    def _wait_until_ready(self):
        deadline = time.monotonic() + _LOAD_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            if self.server_process.poll() is not None:
                raise RuntimeError(
                    'The llama-server process exited unexpectedly while '
                    'loading the model — see the console output above for '
                    'the error. (The model needs a llama.cpp build from '
                    'December 2026 or newer.)')
            if self._is_ready():
                return
            time.sleep(_READY_POLL_INTERVAL)
        raise RuntimeError(
            f'The llama-server did not become ready within '
            f'{_LOAD_TIMEOUT_SECONDS} seconds — see the console output '
            'above.')

    def _auth_headers(self) -> dict:
        """The extra request headers: the API key when one is set (once a
        key is configured, the server rejects unauthenticated requests)."""
        if not self.api_key:
            return {}
        return {'Authorization': f'Bearer {self.api_key}'}

    def _is_ready(self) -> bool:
        request = urllib.request.Request(
            f'{self.server_url}/health', headers=self._auth_headers())
        try:
            with urllib.request.urlopen(request, timeout=2) as response:
                return getattr(response, 'status', response.code) == 200
        except Exception:
            return False

    # --- Captioning ---------------------------------------------------------------

    def get_model_inputs(self, image_prompt: str,
                         image: Image) -> dict:
        return build_caption_messages(image_prompt, Path(image.path))

    def generate_caption(self, model_inputs: dict,
                         image_prompt: str) -> tuple[str, str]:
        payload = {
            'messages': model_inputs,
            **self.get_thinking_fields(),
            'max_tokens': self.max_tokens,
            'temperature': self.temperature,
            'top_k': self.top_k,
            'top_p': self.top_p,
            'repeat_penalty': self.repeat_penalty,
            'seed': self.seed,
        }
        response = self._post_json('/v1/chat/completions', payload)
        thinking, caption, note = split_server_response(
            response, self.thinking_end_token, self.thinking_enabled())
        # The `Remove tag separators in caption` setting is honored:
        # replace the tag separator with a space so the caption is kept
        # as a single free-form tag.
        if self.remove_tag_separators:
            caption = caption.replace(self.context.tag_separator, ' ').strip()
        console_output = '\n\n'.join(
            part for part in (thinking, caption, f'({note})' if note else '')
            if part)
        return caption, console_output

    def _post_json(self, path: str, payload: dict) -> dict:
        url = f'{self.server_url}{path}'
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json',
                     **self._auth_headers()},
            method='POST')
        try:
            with urllib.request.urlopen(
                    request, timeout=_REQUEST_TIMEOUT_SECONDS) as response:
                return json.loads(response.read().decode('utf-8'))
        except urllib.error.HTTPError as error:
            detail = ''
            try:
                detail = error.read().decode('utf-8', errors='replace')[:500]
            except Exception:
                pass
            raise RuntimeError(
                f'The llama-server rejected the request '
                f'(HTTP {error.code}): {detail or error.reason}')
        except urllib.error.URLError as error:
            raise RuntimeError(
                f'Cannot reach the llama-server: {error.reason}')

    # --- Teardown ------------------------------------------------------------------

    def cleanup(self):
        """Terminate the server process. Never raises.

        Called from the worker's `finally` (polite shutdown) and from its
        SIGTERM handler path (`ModelSubprocessManager.cancel()` terminates
        the worker; the handler turns that into a clean exit that runs the
        same cleanup, so the server is never left holding the model's
        memory). A worker killed by SIGKILL cannot run this — on Linux the
        kernel still tears the server down (`_set_parent_death_signal`) and
        on Windows the kill-on-close job does (`_assign_server_to_job`); on
        macOS it may be orphaned (see AGENTS.md). The job handle is
        deliberately not closed here — see `_assign_server_to_job`.
        """
        process = self.server_process
        if process is None:
            return
        self.server_process = None
        try:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2)
        except Exception:
            pass
