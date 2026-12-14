# AGENTS.md

Guidance for AI agents (and new developers) working on the TagGUI-Describe codebase.

Do not commit changes with git unless explicitly asked to do so.

## What this is

TagGUI-Describe is a **fork** of TagGUI, a cross-platform desktop application
written in Python + PySide6 (Qt 6). It loads a directory of images, reads/writes
their tags and descriptions, and provides fast keyboard-driven manual tagging
(autocomplete, token counting, batch rename/delete/reorder, advanced filtering)
plus automatic caption/tag generation using local AI models. Its target users
are people building LoRA training datasets for image models (Stable Diffusion,
Flux, Anima, etc.).

Fork additions over upstream TagGUI (the parts this doc covers that upstream
does not):
- A **pluggable storage layer** (`taggui/models/image_storage.py`): tags and
  descriptions live either in per-image `.txt` caption files (the historical
  format) or in a **local SQLite database keyed by the image's content hash**
  (the default). The two are switchable in Settings, with migration in both
  directions. See "Storage backends and the database" below.
- **Duplicate-content awareness**: images with identical bytes are detected
  in both storage modes (`n/k` indicator, "Duplicates" filter,
  Select/Delete Duplicates); in database mode they additionally share one
  database record and are kept in sync.
- The **PixAI Tagger** (`pixai-labs/pixai-tagger-v1.0`) alongside the WD Tagger
  as the fast "tagger" models (both vectorized — see "Performance notes").
- A **multi-image grid preview** in the image viewer (variant grid). The
  grid is torn down when the proxy model is reset (`modelReset` →
  `exit_grid`): a reset invalidates every stored proxy index, and one used
  after the reset still passes `isValid()`/`model()` checks but dangles —
  dereferencing it (e.g. by a grid-cell `loaded` signal queued before the
  reset) segfaults. The selection sync (or a sort's selection restore)
  re-enters the grid with fresh indices; a refresh that only inserts rows
  does not reset, so the grid survives it via the scheduled variant-group
  resync.
- A **Find Duplicates** dialog (`Tools` -> `Find Duplicates...`,
  `taggui/dialogs/find_duplicates_dialog.py`): a single dialog with two
  modes. **Duplicates** (default) reviews groups of byte-identical images
  (the exact-duplicate port of taggui-plus's dialog); scanning is an
  in-memory group-by over `Image.content_hash` plus `os.stat` — no hashing
  or file reads — and runs automatically when the dialog opens. **Near
  Duplicates** reviews groups of visually similar images via 256-bit pHash
  (`taggui/models/similarity.py` + the `phash` database cache);
  the scan decodes every uncached image and always waits for an explicit
  "Scan". In database storage mode exact-duplicate copies share one tag
  record, so the tag actions (tag-as-`duplicate`, tag merge) are disabled
  there; near-duplicate groups are different content and work in both
  storage modes. See "Find Duplicates dialog" below.
- The **Qwen4-35B-A3B** captioning model, run through a pinned, prebuilt
  **`llama-server`** binary as a subprocess
  (`taggui/auto_captioning/llama_server_captioning_model.py`), alongside
  the in-process llama-cpp-python models. The repo-root `install.py`
  installer creates the `venv/` and downloads that binary into the
  gitignored `bin/` folder (`llama_runtime.py`). See "The auto-captioning
  subsystem" and "Running it" below.

There is **no** web backend, CI, or package manifest
(`pyproject.toml`/`setup.py`) — it is a plain script-based app. There **is**
an in-repo pytest suite (`tests/`, ~950 tests, gated code coverage) —
see "Tests".

## Running it

- Python 3.12 recommended (3.11 works). The code uses `StrEnum` (3.11+) and
  `QFormLayout.RowWrapPolicy`/`setRowVisible` (PySide6 6.3+), so 3.10 and
  older PySide6 will not work.
- **One-shot installer** (repo root): `python install.py` (launchers
  `install.sh` / `install.bat`) — stdlib only, so it runs with the system
  Python before the venv exists. It creates `venv/` (the name the README
  uses), installs `requirements.txt` into it, and downloads the pinned
  llama.cpp `llama-server` binaries into the gitignored `bin/llama.cpp/`
  folder (see `llama_runtime.py`; the Qwen4 model needs them — the GPU
  variant is auto-detected from the driver, `--variant
  cuda12|cuda13|vulkan|cpu` overrides; macOS has no variant choice — the
  single Metal build is installed). Safe to re-run (an existing venv
  is reused, installed variants are a no-op). The pin file's hashes are
  null until `python tools/update_pin.py b13171` fills them — until then
  the installer **refuses** the unverified binaries unless
  `--allow-unverified` is passed.
- Or install manually: `requirements.txt` in a venv. Dependencies are heavy (torch,
  transformers, bitsandbytes, onnxruntime, llama-cpp-python) and take a long
  time. Notes:
  - `llama-cpp-python` is pulled with CUDA wheels via the `--extra-index-url`
    line in `requirements.txt`.
  - `onnxruntime-gpu` vs CPU-only `onnxruntime` is selected by platform
    markers (no GPU build exists for macOS).
  - flash-attention is **not** a requirement (commented out, "confirm it is
    actually needed").
- Run from the repo root:

  ```
  python taggui/run_gui.py
  ```

  **Do not run it as a module** (`python -m taggui.run_gui` fails). Every import
  inside `taggui/` is relative to the `taggui/` directory itself (e.g.
  `from utils.settings import get_settings`, `from widgets.main_window import
  MainWindow`), relying on the script directory being on `sys.path`.
- `TAGGUI_ENVIRONMENT=development` disables the warning/log suppression that
  `run_gui.py` applies otherwise.
- Linux: may need `libxcb-cursor0`.
- Local developer notes live in `dev_local/` (`todo.txt`, `notes.txt`,
  `ui_option_notes.txt`, `architecture.txt`). This directory is **gitignored** —
  it is only present on some machines. Read them if they exist; they track the
  current work-in-progress and known bugs.
- The repo may contain local virtualenvs (`venv` — the one `install.py`
  creates — plus `venv-desktop`, `venv-mobile`, `venv-test-final`) —
  gitignored, leave them alone.

## Tests

There is an in-repo pytest suite (`tests/`, 36 test files, ~950 tests,
including 3 `slow` end-to-end pHash-scan tests). It verifies existing
behavior — it is a regression net, not a spec. The full design, the
per-module tier plan, and the measured numbers live in
`dev_local/testing_plan.md` (gitignored — present on some machines; read it
if it exists).

- **Run it** (repo root, the venv with `requirements-dev.txt` installed):

  ```
  venv-desktop/bin/python -m pytest            # the full suite (the default), gated coverage
  venv-desktop/bin/python -m pytest --no-cov tests/test_x.py  # quick subset
  # (also for `--collect-only` or any no-test run: the coverage gate
  # fails when no tests execute)
  ```

  The default run is the **full suite**: the 3 `slow` tests add only a
  second or two, so deselecting them is not worth it (they keep their
  `slow` marker — `-m "not slow"` skips them if you ever want to). The run
  is **headless and dependency-free**: offscreen Qt, no network, no GPU,
  no display, and none of `torch`/`transformers`/`onnxruntime`/
  `llama_cpp` are imported (a tier-0 subprocess check asserts this). It is
  **sequential by contract** — process-global QSettings paths, module
  globals, and single-writer SQLite DBs make xdist unsound.
- **Configuration**: `pytest.ini` (`addopts` = `-ra --cov=taggui
  --cov-fail-under=72`, the `slow`/`heavy` markers — `slow` still tags the
  pHash-scan tests, `heavy` is reserved and unused) and `.coveragerc`
  (`source = taggui` — a *directory*, because the app imports as top-level
  modules — with the gate omitting `run_gui.py` and the real-model backends
  that only run with a model loaded). The coverage gate fails the run if
  the total drops below the floor; the floor is baseline-1 and should be
  **raised** when a change adds tests.
- **Fixtures** (`tests/conftest.py`, `tests/helpers.py`):
  - `fresh_settings` (autouse): clears QSettings before each test; the INI
    itself lives in a session temp dir — the session fixture
    `_qsettings_path` points `XDG_CONFIG_HOME` there, because
    `QSettings.setPath` is a silent no-op in the installed PySide6 (a
    `setPath`-based redirect keeps writing the developer's real settings
    file; `test_settings_ini_is_redirected` guards against that).
  - `isolated_env` (autouse): a per-test `XDG_DATA_HOME` (so the default
    SQLite database path is temp and per-test) and yields the DB path.
  - `stubbed_dialogs` (autouse): `get_confirmation_dialog_reply` patched
    to always-Yes in every module that imported it, plus the
    `QMessageBox` statics; `QFileDialog` is deliberately **not** stubbed —
    tests that need it monkeypatch the name binding in the consuming
    module (the module-level `from ... import` shadowing means a patch of
    the definition site alone is invisible to it).
  - `trash_stub`: stubs the app's `QFile` binding (renames into a temp
    trash dir instead of the real Recycle Bin) — a class-level patch of
    `QFile.moveToTrash` is a silent no-op in this PySide6 build.
  - `load_images` / `make_image_list_model` / `main_window`: load a
    directory of generated images into a fresh `ImageListModel`
    (sqlite or text backend) or a full `MainWindow`, waiting for the
    background directory load to finish.
  - `make_image`/`make_duplicate` (`tests/helpers.py`): real decodable
    files; "distinct" images use `os.urandom` pixels — the database is
    keyed by **content hash**, so byte-identical images from a prior run
    collide with its records and updates silently no-op.
- **Test-file conventions** (hard-won, see `dev_local/testing_plan.md` §9
  for the full list):
  - `QWidget.isVisible()` is False for every child of a not-shown
    top-level window — assert child visibility with `isVisibleTo(parent)`.
  - `FilterLineEdit` instances are expensive to recreate in this PySide6
    build; `tests/test_filters.py` keeps one long-lived module-level
    singleton — do not regress that.
  - Qt worker threads post events (e.g. `thumbnail_ready`) that are still
    in the queue when a test's `blocker.wait()` returns; the dialog
    fixture destroys its C++ objects via `deleteLater()` +
    `processEvents()` on the GUI thread (never in the cyclic GC, which can
    collect them mid event loop in a later test and segfault).
  - `wait_for_pending_work()` must not be used mid-test to wait for batch
    saves; use the model's `save_thread_pool.waitForDone()`.
  - `qtbot.waitSignal(...)` returns a `SignalBlocker` immediately — wait
    with `blocker.wait()`; `QItemSelectionModel.SelectionFlag` has no
    `Add` (add = `SelectionFlag.Select`); `QTest.mouseClick` takes
    `stateKey`/`pos` keywords.
- **What is deliberately not tested**: the real-model captioning backends
  (need a GPU + a model download — the subprocess protocol, the thread,
  and the settings plumbing are covered instead; the llama-server
  backend's pure helpers — binary resolution, the build check, the
  response split, the download path with a stubbed `snapshot_download`,
  the job-object struct — are covered offline, but no server is ever
  started), the paint paths and
  flicker behavior of the big widgets (verified by hand in the GUI), and
  the `QFileDialog`-driven flows (the helpers underneath —
  `move_images_to_folder`, `trash_images` — are tested directly).

## Repository layout

```
taggui/run_gui.py                  Entry point (QApplication, warning suppression,
                                   PyInstaller `compile_worker` re-exec hack)
taggui/widgets/main_window.py      MainWindow: assembles everything, menus,
                                   shortcuts, signal wiring (the app's "glue")
taggui/widgets/image_list.py       Images pane; FilterLineEdit with the pyparsing
                                   filter grammar; the "Sort by" row (nine
                                   fields, persisted — see "Image list"
                                   sorting); image context menu actions;
                                   `trash_images` / `move_images_to_folder`
                                   (shared file-move helpers, also used by the
                                   Find Duplicates dialog)
taggui/widgets/image_tags_editor.py Tag pane: TagInputBox (autocomplete),
                                   tag list, token counter, description editor
taggui/widgets/group_tags_panel.py Grouped tags view for multi-image
                                   (variant) selections: every tag across the selection with a
                                   k/N count badge, stable order, "Only differences" filter
taggui/widgets/all_tags_editor.py  All Tags pane: click action, sort, rename,
                                   delete of tags across images
taggui/widgets/auto_captioner.py   Auto-Captioner dock: settings form (per-model
                                   show/hide), Start/Cancel button, console,
                                   owns ModelSubprocessManager
taggui/widgets/image_viewer.py     Full-resolution image display (background load)
taggui/models/image_list_model.py  Core data model: Image list, directory load,
                                   undo/redo, ALL batch tag operations, disk I/O
                                   (reads/writes go through the active storage
                                   backend; syncs duplicate-content images)
taggui/models/image_storage.py           Storage layer: ImageStorage ABC + TextFileStorage (.txt) and SqliteStorage (SQLite keyed by content hash); schema/migrations, content hashing, DB tag names, import/export, clear/migrate; schema v4 adds the `phash` cache (256-bit pHash + mirror, hex TEXT) and the ignored-similarity group table, v5 drops the pair table an earlier v4 build created, v6 adds the `similarity_kept_images` table the Find Duplicates dialog's Near Duplicates mode remembers its keep picks in
taggui/models/similarity.py        pHash core for the Find Duplicates dialog's
                                    Near Duplicates mode: `compute_phash` /
                                    `compute_phash_mirrored` (ImageHash,
                                    256 bits), hex round-trip, threaded
                                    `compute_neighbors` (LUT Hamming pass),
                                    non-transitive `seed_group`; numpy at
                                    module level, imagehash/scipy only
                                    inside the compute functions (the module
                                    is imported only when the dialog opens)
taggui/models/proxy_image_list_model.py  Filter evaluation (recursive AST walk)
taggui/models/tag_counter_model.py       Tag frequency counter (autocomplete source) + apply_tag_delta (incremental update)
taggui/models/proxy_tag_counter_model.py Sorting/filtering for the All Tags list
taggui/models/image_tag_list_model.py    QStringListModel for one image's tags
taggui/models/image_export.py        Export Images: copy/symlink/hard-link the
                                    image files into an output folder (unique
                                    names) and write their caption files
taggui/models/tag_suggestion_model.py  TagSuggestionModel: the (tag, count)
                                    pairs behind the Add Tag box's completer
taggui/auto_captioning/auto_captioning_model.py        ABC: prompt template vars,
                                   get_image_prompt, abstract hooks
taggui/auto_captioning/transformers_captioning_model.py  Hugging Face backend
                                   (device/dtype/4-bit, bad/forced words,
                                   generation, postprocessing)
taggui/auto_captioning/llama_captioning_model.py       llama-cpp-python (GGUF)
                                   backend: chat handler, data-URI images,
                                   generation params, thinking settings
taggui/auto_captioning/llama_server_captioning_model.py  llama-server subprocess
                                   backend (Qwen4): server lifecycle (random
                                   API key, build check, kill-on-close job
                                   object), loopback HTTP client, second-shard
                                   layout (n-gram table choice), download path
                                   — never imports `llama_cpp`
taggui/auto_captioning/image_utils.py  Shared image helpers: the data-URI
                                   encoder (WebP → PNG conversion) and the
                                   caption message list both llama backends use
taggui/auto_captioning/llama_settings.py   The llama backends' load and
                                   thinking settings as plain data (KV cache
                                   type map, per-model defaults, per-model
                                   reasoning-effort values, `Llama`
                                   kwargs / template-variable builders,
                                   thinking-block splitting) — pure Python,
                                   imported at app startup by the settings form
taggui/auto_captioning/captioning_thread.py   QThread that drives a captioning run
                                   (per-image loop, caption position logic)
taggui/auto_captioning/model_subprocess_manager.py  Spawns/reuses the worker
                                   subprocess, request/response queues
taggui/auto_captioning/model_worker.py   Runs inside the subprocess: load model,
                                   serve caption/update-settings/shutdown requests
taggui/auto_captioning/worker_context.py  Stand-in for the old GUI objects inside
                                   the subprocess
taggui/auto_captioning/models_list.py     MODELS list (combo box) +
                                   get_model_class(model_id) dispatch
taggui/auto_captioning/models/*.py        One small subclass per model family
taggui/auto_captioning/settings_group.py  SettingGroup enum (UI show/hide groups)
taggui/dialogs/*.py                      Find & Replace, Batch Reorder, Settings
                                   (storage backend + database path), Export Images,
                                   Filter Help, Find Duplicates (dual-mode
                                   exact / pHash near-duplicate review
                                   dialog), multi-image caption
                                   confirmation dialogs
taggui/utils/*.py                        Settings helpers, Image dataclass,
                                   enums, thumbnail generation, QSettings-backed
                                   widgets, small Qt utilities
clip-vit-base-patch32/                   Bundled CLIP tokenizer (for the
                                   Stable Diffusion token counter only)
images/                                  App icon and README screenshots
taggui.spec                              PyInstaller build spec
install.py                               One-shot installer (stdlib only):
                                   creates `venv/`, installs requirements.txt,
                                   downloads the pinned llama.cpp binaries
                                   (launchers: install.sh / install.bat)
llama_runtime.py                         Managed llama.cpp runtime (stdlib
                                   only): pin file, GPU/driver detection,
                                   asset selection, download + SHA-256 verify
                                   + extract into `bin/llama.cpp/`, version
                                   check
llama_cpp_pin.json                       The pin: build b13171 + per-variant
                                   asset names (hashes null until
                                   `tools/update_pin.py` fills them)
tools/update_pin.py                      Fills the pin file's SHA-256 hashes
                                   (downloads every release asset)
bin/                                     Gitignored: the managed llama.cpp
                                   binaries
dev_local/                               Gitignored local dev notes (if present)
```

## Core concepts

### Data model

- `Image` (in `taggui/utils/image.py`) is a plain dataclass:
  `path: Path`, `dimensions`, `tags: list[str]`, `description: str`,
  `thumbnail`, plus the fork's `content_hash: str | None` (the stable
  xxh3-128 hash of the file's content — the key of the image's database
  record, set by the storage backend when it loads the image; in text-file
  mode it still keys the on-disk thumbnail cache and drives the duplicate
  detection; `None` only when the hash could not be resolved),
  `duplicate_count: int` (how many of the loaded images share this image's
  content, itself included; set when the directory loads), and
  `duplicate_position: int` (this copy's 1-based position among them).
  `ImageListModel` (`taggui/models/image_list_model.py`) owns the list, the
  undo/redo stacks, and all persistence — routed through the active storage
  backend (see "Storage backends and the database").
- `ImageListModel.data(index, Qt.ItemDataRole.UserRole)` returns the `Image`
  object itself — this is how all code gets image data.
- `ImageListModel.proxy_image_list_model` and `.image_list_selection_model`
  are **back-references assigned in `MainWindow.__init__` after
  construction** (circular wiring; the model needs them for scope checks like
  "Filtered images" / "Selected images").
- The tag separator (default `,` + optional space) is read from QSettings via
  `get_tag_separator()` **once at `ImageListModel` construction** and captured
  by both storage backends. Changing it in Settings requires an app restart
  (the Settings dialog warns about this).
- `Image` field order matters: `content_hash`, `duplicate_count`,
  `duplicate_position` are trailing fields with defaults; keep new fields
  after them if you add any.

### Storage backends and the database

Fork addition: tags and descriptions do not have to live in `.txt` files.
`taggui/models/image_storage.py` is the pluggable storage layer:

- `ImageStorage` (ABC): `load_image(image_path) -> (tags, description,
  content_hash | None)` and `save_image(image)`; the class attribute
  `shared_content_records` (True only on `SqliteStorage`) tells the model
  whether duplicate copies share a storage record.
- `TextFileStorage` — the historical format: a `<stem>.txt` caption file next
  to the image containing `tags joined by the tag separator` + `"\n\n"` +
  `description`. Read/write use `errors='replace'`; a failed read must never
  hide an image (return empty tags/description instead). It also resolves
  each image's content hash on load through the database's `hash_cache`
  machinery (`_connect_reusable` + `_resolve_content_hash`, buffered and
  written by `flush_hash_cache`), so the thumbnail cache and duplicate
  detection work in text-file mode — but it **never reads or writes the
  `images`/`tags`/`image_tags` record tables** (see the D1 gotcha below).
  `database_path` therefore matters in text-file mode too; an unusable
  database degrades to "cache skipped" (`content_hash=None`), never to
  "image hidden".
- `SqliteStorage` (the **default**) — one SQLite database keyed by the image's
  **content hash** (`compute_content_hash`, xxh3-128 over 1 MiB chunks —
  switched from blake2b for speed, `dev_local/perf_hash_thumbnails_report.md`),
  so identical images in different folders share one record and always show
  the same tags. Computed hashes are cached in the database (schema v3
  `hash_cache`, keyed by path + size + mtime_ns + ctime_ns + inode — see
  "Schema"), so re-opening a folder whose files are unchanged does not
  re-hash them. The directory-load path reuses one connection per worker
  thread (`_connect_reusable`, validated per call by file device/inode and a
  `SELECT 1`; the calling thread is the sole owner — callers never close it).
  The cache is a **dict keyed by `threading.get_ident()`** guarded by a lock,
  deliberately *not* `threading.local()`: that state is intermittently lost
  on Qt's QThreadPool native worker threads (measured 16/101 reads lost on
  a heavily-reused thread), which silently defeats the reuse. `save_image`
  and the one-shot helpers keep a fresh `_connect`, so a writer never shares
  a connection with a directory-load worker thread. Computed cache rows are
  **buffered and written in batches** (see the `hash_cache` schema note and
  `SqliteStorage.flush_hash_cache()`), because one commit per image makes
  every worker thread contend for the single write lock.
  `PRAGMA foreign_keys = ON` and `busy_timeout = 5000`; schema migrations run
  on connect, serialized by a module-level lock (fresh first loads race on
  the DDL without it).
- `get_storage_backend()` reads the `storage_backend` setting (`'sqlite'` |
  `'text'`, default `'sqlite'`); `get_image_storage()` constructs the active
  backend; `ImageListModel.set_storage()` switches it (called by
  `MainWindow._apply_storage_backend` after a confirmed switch, which also
  reloads the directory so the in-memory data comes from the new storage).

**Schema** (v6; version tracked in `PRAGMA user_version`, future changes
appended to `_MIGRATIONS`, each step in its own transaction, all DDL
`IF NOT EXISTS` so concurrent first connections don't fail):

- **Never reuse a schema version number with different content.** An earlier
  build of this app used version 2 for a `path_index` table, so real
  databases exist at `user_version` 2 without `hash_cache`. The current
  `_MIGRATIONS` therefore has a deliberately empty v2 step and creates
  `hash_cache` at v3. Databases from the earlier build keep their
  `path_index` table (the current code never reads it; it is left for
  rollback safety).

- `images(hash TEXT PRIMARY KEY, description TEXT)` — one row per distinct
  image content.
- `tags(id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE)` — the
  de-duplicated set of all tag names ever stored (case-sensitive, as in the
  caption files).
- `image_tags(image_hash REFERENCES images(hash) ON DELETE CASCADE,
  tag_id REFERENCES tags(id), position INTEGER, PRIMARY KEY (image_hash,
  position))` — which tags an image has, in order; index
  `image_tags_tag_id` for tag → images lookups.
- `hash_cache(path TEXT PRIMARY KEY, size, mtime_ns, ctime_ns, inode, hash)`
  (v3) — file identity → content hash, so an unchanged file is re-identified
  in one indexed lookup instead of being re-read and re-hashed. Trusted only
  when **all five** stat fields match together: `ctime` cannot be restored
  from userspace, so a byte-swap with a restored mtime still re-hashes (the
  same class of trust as git's index stat cache). On a miss the file is
  hashed and the row is **queued** (`_buffer_hash_cache_row`) rather than
  committed per image: a per-image commit makes every load worker thread
  contend for the database's single write lock (measured ~+0.5–2.8 ms/image
  under 8 threads), which dominated the cold-load cost. The buffer (module
  global, lock-guarded) flushes itself at `_HASH_CACHE_FLUSH_THRESHOLD` rows
  (one `executemany` + one commit, best-effort — failed rows are re-queued
  and never raised, since a load must never fail over an unwritten cache),
  and the remainder is flushed by `SqliteStorage.flush_hash_cache()`, which
  `ImageListModel.on_directory_loaded` calls on the GUI thread after all
  worker tasks have finished (fresh connection). Losing the buffer (crash)
  is safe: the rows are derived data and the files are simply re-hashed on
  the next load.
- `phash(hash TEXT PRIMARY KEY, phash TEXT NOT NULL, phash_mirror TEXT,
  phash_version INTEGER NOT NULL)` (v4) — the Find Duplicates dialog's
  perceptual-hash cache (Near Duplicates mode), keyed by content hash:
  `phash` is the 64-hex-char 256-bit pHash, `phash_mirror` the mirrored
  image's pHash (NULL until a "Match mirrored versions" scan computes it),
  `phash_version` distinguishes hash algorithms/parameters (old-version rows
  are recomputed). Written in batches like `hash_cache` (the scan runs in
  worker threads; `flush_phash_cache`). "Clear similarity cache" wipes it.
- `ignored_similarity_groups(group_key TEXT PRIMARY KEY, seed_hash TEXT NOT
  NULL, mode TEXT NOT NULL, threshold_key TEXT NOT NULL)` (v4) — the
  dialog's group dismissals (`'phash:<threshold>:<seed_hash>'` /
  `'exact:<content_hash>'`). An earlier build of the v4 step also created
  an `ignored_similarity_pairs` table (the pairwise "never group these two
  together" exclusions, removed with the per-pair ignore feature); the v5
  step drops it again (`DROP TABLE IF EXISTS` — a no-op for databases that
  migrated to the current v4, which never had it). "Clear group data"
  wipes it (together with the `similarity_kept_images` keep picks),
  keeping the `phash` cache.
- `similarity_kept_images(hash TEXT PRIMARY KEY, kept INTEGER NOT NULL)`
  (v6) — the dialog's remembered keep picks (Near Duplicates mode only),
  keyed by the image's content hash. Three states: **no row** = default
  (kept only when the image is its group's representative), `kept = 1` =
  the user explicitly kept it, `kept = 0` = the user explicitly un-kept it
  (an explicit "no" that wins over the representative default). Only
  deviations from the default are stored (one row per image the user
  actually touched); a content back in its default state has its row
  deleted, and the dialog's destructive actions (delete/move) remove the
  rows of the images they act on. The dialog holds an in-memory mirror
  (`_kept_picks`, loaded in `__init__`) and batches each group's new picks
  into one `update_similarity_kept` connection. No foreign key to `images`,
  like the `phash` cache and ignored groups: in text-file storage mode no
  `images` record exists for the content, and orphan rows are bounded by
  the destructive actions. "Clear group data" wipes the whole table at
  once (the dialog also clears its in-memory `_kept_picks` mirror), so a
  rescan re-seeds every group from the representative default.

**Semantics to preserve:**
- `SqliteStorage.load_image` stats the file, resolves its content hash from
  `hash_cache` (or computes it and queues the cache row for a batched write
  on a miss), then looks up the record. **When no record exists, it imports a caption file
  into the database** (additive only — never overwrites an existing record).
  This is the text → database import path that runs on first load of each
  image.
- `save_image` upserts via `_upsert_image`: update the description, replace
  the image's `image_tags` rows, `INSERT OR IGNORE` the tag names. **Old tag
  rows are never deleted** — every tag ever stored stays available as a tag
  suggestion. Do not "clean up" the `tags` table; the suggestions rely on it.
- Database failure (corrupted file, unreadable filesystem) degrades: loads
  fall back to the caption file so images stay visible; saves retry against
  the database and surface an error. A failed save must not sync the
  duplicate copies to unsaved values (see `write_image_tags_to_disk`).
- Helpers: `get_database_tag_names(db_path)` (all tag names, alphabetical —
  feeds the tag suggestions), `clear_database(db_path)` (wipes records, keeps
  the file, schema and the still-valid `hash_cache` — it is derived data and
  clearing records does not change any file's content),
  `import_images(images, db_path)`,
  `export_images_to_text_files(images, tag_separator)` (writes caption files
  next to the images; used by `ImageListModel.export_loaded_images_to_text_files`
  when switching to text-file storage), `migrate_database(old, new)` (moves
  the DB file: copy, verify size + content hash, then delete the original — a
  failed move never destroys the only copy).
- Database location: the `database_path` setting, or the platform default
  (Windows `%LOCALAPPDATA%/TagGUI-Describe/`, macOS
  `~/Library/Application Support/TagGUI-Describe/`, Linux
  `$XDG_DATA_HOME` or `~/.local/share`) with file name
  `taggui-describe.sqlite3`.

**Duplicate-content handling** (both storage modes): loaded images that share
a content hash form a duplicate group; `ImageListModel._duplicate_index` maps
each hash to its rows. The image list shows an amber `n/k` indicator on
duplicates, the proxy model has a `filter_duplicates` toggle (always visible;
it keeps images with `duplicate_count >= 2`), and the context menu offers
"Select Duplicates" and "Delete Duplicates…".
In database mode the copies share one record, so
`_sync_duplicate_images` (called after every successful save via
`write_image_tags_to_disk`) copies the saved tags/description to the other
in-memory copies and emits `dataChanged` for them (suppressed while an
undo/redo restore is in progress; deferred into the batch's combined
`dataChanged` while a batch operation runs — see
`_begin_batch_sync`/`_finish_batch_rows`). In text-file mode the copies each
have their own caption file, so that sync is skipped by the
`shared_content_records` guard at the top of `_sync_duplicate_images` —
"tag all copies" is done via "Select Duplicates" + a batch operation on the
selection.

### Find Duplicates dialog

Fork addition (`taggui/dialogs/find_duplicates_dialog.py`, opened from
`Tools` -> `Find Duplicates...`, no keyboard shortcut). One dialog with two
modes (combo near the top, persisted in `similarity_mode`; a stored value
that is not one of the combo's items leaves the combo on its first item,
`'Duplicates'` — `QComboBox.setCurrentText` is a no-op for non-item
values):

- **Duplicates** (default) — the exact-duplicate port of taggui-plus's
  dialog. It finds loaded images with byte-identical content and shows each
  group side by side.
- **Near Duplicates** — visually similar images via 256-bit pHash
  (`taggui/models/similarity.py`). The group header text switches
  `'Exact duplicates'` <-> `'Near duplicates'` with the mode, and the
  mode-dependent controls (slider, mirror option, clear-cache button) are
  shown only in Near Duplicates mode.

Both modes show each group side by side. The user picks which images to
keep — in Duplicates mode exactly one (an exclusive "Keep" radio, the keep
rule's pick by default); in Near Duplicates mode one or more ("Keep" check
boxes, the group's representative by default). The current results' kept
state is in memory (the dialog's `_kept_images` path set, mirrored by the
cards' widgets) and survives a "Show ignored" toggle and a regroup (picks
follow their kept images). In **Near Duplicates mode only**, the picks are
also **remembered in the database** (`similarity_kept_images`, schema v6 —
the user's per-image decisions, keyed by content hash): they survive a
close/reopen, a mode switch and a rescan (a fresh scan still clears the
in-memory `_kept_images`, but each group's cards are re-seeded from the
persisted picks — kept when the user explicitly kept the content, otherwise
the representative by default, and an explicit `0` wins over the
representative default). Only deviations from the default are stored, and
returning an image to its default state deletes its row. The destructive
actions (delete/move) forget the picks of the images they act on, so a
stale decision does not resurface for a byte-identical file loaded later.
Duplicates mode is deliberately unchanged: its picks are in-memory only
(seeded from the keep rule) and nothing is written. The actions then act
on the non-kept members of each non-ignored group (delete to Recycle Bin,
move to a folder, tag as `duplicate`), optionally copying their tags to
the kept images first — to every kept one, when a group keeps several.
The global "Other images:" buttons act on all groups at once; each
group's header additionally carries its own `Delete (n)` / `Move (n)`
buttons that act on that group alone (see "Per-group Delete/Move" below).

- **Duplicates scan** — an in-memory group-by over `Image.content_hash`
  plus one `os.stat` per image (size + `mtime_ns`, for the cards and the
  keep rules), run on a `QThreadPool` worker following the repo's
  background-work convention (strong-reference registry + generation
  counter, cancellable). No file is re-read or decoded. Because it is
  instant, it **runs automatically when the dialog opens** (deferred to the
  first `showEvent`, so a dialog that is constructed but never shown never
  scans). Images with `content_hash is None` (the hash could not be
  resolved, e.g. text-file mode with an unusable database) are excluded and
  reported as skipped. Groups are sorted largest-first; members by
  `(width*height, size, mtime_ns)` descending.
- **Near Duplicates scan** — `_PhashScanTask` (same QThreadPool pattern,
  its own registry, `Signal(object)` finished payload — a `Signal(dict)`
  corrupts payloads across queued connections) in three phases: (1) resolve
  the pHash of every distinct content hash in scope (database `phash`
  cache first, then ImageHash for the misses — with "Match mirrored
  versions" on, the mirrored hash too; computed rows are buffered like
  `hash_cache`), (2) compute the neighbor links with
  `similarity.compute_neighbors` (threaded LUT Hamming pass over 32-byte
  hashes), (3) group with `similarity.seed_group` (non-transitive: an
  image joins a group only within threshold of the group's *representative*;
  seeds greedy by `(link count, area, size, path)`, counting links in
  both directions). With "Match mirrored versions" the pair distance
  `min(direct(i, j), hamming(i, mirror_j))` is *not* symmetric, so a
  link counts in either direction — for the seed's degree and for
  joining (a flipped copy that links only to the representative joins
  its group instead of being stranded); each image is a member of at
  most one group. `seed_group` still emits a 1-image group for an
  image whose links were all absorbed by earlier groups
  (non-transitivity forbids merging it into another group), and the
  dialog **drops 1-image groups** — every shown group has at least two
  images. The scan decodes
  every uncached image and always waits for an explicit "Scan" press.
  The **Max pHash difference** slider (0–100, persisted in
  `similarity_phash_max_distance`, default 6) and "Match mirrored
  versions" (`similarity_match_mirrored`) are **inert until a "Scan"
  press** — moving/toggling them only persists the value. A "Scan"
  press then re-groups the cached neighbor lists in memory when the
  scanned image set and the mirror option are unchanged and the slider is
  at or below the scanned threshold (no file is re-read, no distance
  pass), and re-runs the distance pass on the cached hashes otherwise
  (raising the slider above the scanned threshold, or a changed mirror
  option, which changes the pair distances). The grouping — and
  therefore the groups' persisted keys — runs at the *applied*
  threshold (the slider's value at the last scan or fast regroup,
  `_applied_threshold`), never at the live slider value. "Clear
  similarity cache" wipes the `phash` rows **and drops the dialog's
  in-memory scan state** (`_reset_near_scan_state`): the next "Scan"
  must be a full rescan (re-decode + re-hash), not the fast in-memory
  regroup — the regroup would serve the stale neighbor lists and never
  rebuild the cache. The shown results (already-built cards) are kept
  until that rescan; regroup paths early-return on the empty state.
  "Clear group data" (both modes, replacing the old "Clear group
  ignores") is the counterpart: it wipes the persisted group dismissals
  **and** the remembered keep picks (`clear_group_ignores` +
  `clear_similarity_kept`), clears the dialog's in-memory mirrors
  (`_ignored_groups`, `_kept_picks` — the latter is what made keep
  picks survive an ordinary "Clear group ignores"), and clears the
  current results (`_clear_results` + actions disabled): a blank slate,
  no in-place regroup — the next "Scan" re-seeds every group from the
  defaults and, in Near Duplicates mode, from the kept `phash` cache
  (no re-decode). The button is disabled while a scan runs (a clear
  mid-scan would let the finish handler restore the groups on top of
  the blank slate), like the scan and clear-cache buttons.
- **Keep rules** — `Largest resolution`, `Largest file`, `Newest file`,
  `Oldest file` (a missing mtime can never be picked by a file-date rule:
  the "newest" rule maps it to the oldest possible date, the "oldest" rule
  to the newest), `Most tags`; ties fall back to resolution then the
  earliest member. In Duplicates mode the cards are built with the keep rule already
  applied; in Near Duplicates mode the representative (first member) is the
  default kept image. "Apply to all groups" re-picks every non-ignored
  group: in Duplicates mode it re-picks the keep rule's keeper, in Near
  Duplicates mode it resets the group to the single best image under the
  rule (unchecking the other kept images).
- **Settings** (QSettings-backed widgets, persisted): `duplicate_scan_scope`
  (`'All images'` default), `duplicate_keep_rule` (`'Largest resolution'`
  default), `duplicate_merge_tags` (default `False`), `duplicate_move_directory`
  (the folder the "Move to folder..." picker opens at — the last folder
  duplicates were moved to, written by `_perform_move`; empty means the
  app's directory, and a remembered folder that no longer exists falls back
  to it), `duplicate_card_size` (50–600, default 140 — the card
  thumbnail's edge length; the "Card size" slider in the dialog, visible
  in both modes), `similarity_mode`
  (`'Duplicates'` default), `similarity_phash_max_distance` (6),
  `similarity_match_mirrored` (False), `similarity_show_ignored` (True —
  whether ignored groups are shown in black and white or hidden entirely).
- **Tag actions** go through `add_tags_per_image` (one undo step, one
  combined `dataChanged`) and are **disabled in Duplicates mode when
  `storage.shared_content_records` is True** (database mode): there any tag
  change to one copy syncs to all copies (`_sync_duplicate_images`), so
  "tag only the extras" cannot exist, and the tag merge is a no-op. Near
  Duplicates groups are different content (different records), so the tag
  actions work in both storage modes there; when a Near Duplicates group
  keeps several images, the merge copies the non-kept members' missing
  tags into **every** kept image.
- **Delete** reuses `trash_images` (Recycle Bin; a caption still used by a
  remaining loaded image is kept). **Move** uses `move_images_to_folder`
  (`widgets/image_list.py`): existing files are never overwritten (a
  colliding name gets a numeric suffix), an image is never placed next to a
  caption file it would silently adopt, and a caption shared by two loaded
  images is copied until the last user is moved. Neither action touches the
  database: records are keyed by content (a moved file's stale `hash_cache`
  row is simply re-resolved on the next load). Both destructive actions
  then call the dialog's `reload_callback` (`MainWindow.reload_directory`,
  the fast diff path) — no auto-rescan. The global buttons clear all
  results (and the last scan's in-memory state in Near Duplicates mode);
  the per-group ones remove only the acted-on group's box and **keep**
  the scan state, so the remaining groups regroup live (see "Per-group
  Delete/Move" below).
- **Ignore / show ignored** — the group's "Ignore this group (leave all
  its images untouched)" **checkbox** (checked when the group is ignored;
  toggling it ignores/un-ignores) persists a dismissal in
  `ignored_similarity_groups`, keyed `'phash:<threshold>:<seed_hash>'` in
  Near Duplicates mode (so it is threshold-specific — the *applied*
  threshold the grouping was computed at) and `'exact:<content_hash>'` in
  Duplicates mode. Toggling is applied **in place** by
  `set_group_ignored`: persist, update `_ignored_groups`, then flip
  `cards_scroll.setEnabled` and run `update_relations()` on the existing
  `_GroupCards` — no box is rebuilt (parity with taggui-plus's
  `setEnabled`-only toggle), so the toggle can never flicker. The "Show
  ignored" checkbox is **persisted** (`similarity_show_ignored`, a
  `SettingsBigCheckBox`, default **On**) and is restored when the dialog
  reopens (and drives the grouping on open): ignored groups stay visible
  with
  their **cards rendered in black and white** — the group's `cards_scroll`
  is disabled (`_GroupCards` sets `setEnabled(not self.ignored)` at
  construction; the toggle flips it in place), and the Fusion style
  desaturates disabled widgets, so the thumbnails, labels, "+N more" tile
  and the *kept but disabled* "Keep" widgets all read as inert, like the
  ignore behavior in taggui-plus (the keep widgets are built for every
  member, ignored groups included — the disabled card area grays them out
  and makes them unclickable); the cards are also
  unclickable (no preview, no keep picking, no card menu). With the
  checkbox **off**, ignoring a group hides it **right away, in place**:
  `set_group_ignored` calls `_hide_group_cards`, which drops the group
  from `_groups`/`_group_cards` (exactly what the rebuild
  `_apply_grouping` would compute with "Show ignored" off), hides the
  box, and — because hiding a layout item only *posts* a layout request —
  forces the re-layout (`results_layout.activate()`) and the container
  resize (`_sync_results_container_size`) synchronously, so the very next
  paint is the final state (no gap, no leftover box, no one-frame
  background difference below the content). The other groups' boxes are
  untouched; hiding the last group leaves the "no groups" status with the
  actions disabled. The user's place in the list is preserved too — by
  two parts, because two things would otherwise move the scrollbar:
  (1) the *focus*: the box being hidden contains the just-clicked Ignore
  checkbox, and hiding a focused widget makes Qt move the focus to a
  fallback widget and *synchronously* scroll the scroll area to make the
  newly focused widget visible (that invisible hand is what jumped the
  list — the "ignore the top item while at the top and the scrollbar
  moves down" report); `_redirect_focus_out_of_results` therefore runs
  **before** `box.hide()`: if `QApplication.focusWidget()` is inside
  `results_container`, the focus goes to the "Show ignored" checkbox
  (always visible in the header, scrolls nothing, and it is the very
  control that brings hidden groups back); (2) the *layout*: everything
  below the hidden box shifts up by the box's height plus the layout's
  spacing, so the scroll offset must shrink by whatever part of the box
  was above the current offset. The re-assertion
  (`verticalScrollBar().setValue(new_offset)`) runs **unconditionally**
  after the synchronous re-layout — *not* guarded by `new_offset !=
  offset`: the re-layout may have clamped the value, and anything that
  moved it during the hide is corrected, which is exactly the cases the
  guard would have skipped (hiding the first group while at the top
  stays at the top, the next group coming to the top; hiding a group
  below the viewport leaves the offset alone). A hidden group's checkbox
  is
  unreachable (the whole
  box, header included, is hidden), so un-ignoring it means toggling
  "Show ignored" back on (rebuild) or "Clear group data" (the next
  "Scan" then shows the group). While the
  group is shown ignored, its header (title and its controls) stays
  normal and fully usable, so it can still be un-ignored or opened as a
  selection.
  Everything that *structurally* changes the boxes — the "Show ignored"
  toggle, a new scan — goes through
  `_apply_grouping` → `_show_groups`, which rebuilds **atomically** (a
  visible rebuild must never flicker either): all replacement boxes are
  built first, parentless and therefore invisible (`processEvents()`
  every 40 cards), then under one
  `results_container.setUpdatesEnabled(False)` window the old boxes are
  `hide()`d **before** `deleteLater()` (a taken-out widget is still a
  visible child of the container at its old position until it is
  destroyed — painting it there alongside the replacements is what
  flickers) and every replacement is inserted with `_insert_group_box`,
  which also *force-delivers* the box's Show event (`box.show()` +
  `QCoreApplication.sendPostedEvents(box, QEvent.Type.Show)`) —
  inserting a parentless box only *posts* that event, and without
  forcing it the first paint after the swap would miss the new boxes
  (one blank frame of flicker). The first paint after the window closes
  is the final state. The user's place in the list is preserved across
  the rebuild the same way: before the swap, `_show_groups` records the
  scroll offset and which box the viewport top is in, identified by
  *group key*, not object identity (`_group_key_of`: the `group_key` of
  the `_SimilarGroup` in Near Duplicates mode, `exact:<content_hash>` in
  Duplicates mode — the same keys the ignore persistence uses, so they
  are stable across rebuilds even though Near Duplicates mode re-creates
  the `_SimilarGroup` objects); after the swap — inside the paint-
  suppressed window, after a forced `results_layout.activate()` so the
  replacement boxes' `y()` positions are final — `_restore_scroll_anchor`
  scrolls the rebuilt box of the same group back to the viewport top at
  the same inset. If that group's box was not rebuilt (it was ignored
  and "Show ignored" is off, so it is hidden), the first rebuilt box
  after it in the old order takes its place (its top at the viewport
  top, exactly as the in-place hide does); if nothing was rebuilt after
  it, the offset is clamped to the smaller maximum (the user was at the
  bottom, and stays at the bottom); if the viewport top was above the
  first box, the offset stands. `_remove_group_cards` (hides *all* boxes
  during the swap) runs the same focus redirect as `_hide_group_cards`
  first — a card-menu action leaves the focus inside a box about to be
  hidden — and the no-groups branch scrolls to 0. "Show next 100 groups"
  appends via
  `_add_group_cards`, which uses the same `_insert_group_box`. Every
  path that adds or removes boxes also calls
  `_sync_results_container_size()`: the scroll area (widget resizable)
  defers resizing its container to the next event loop pass, so the
  container otherwise keeps its old height for one frame and the area
  below the content is painted with the container's background instead of
  the viewport's — the helper resizes it now (viewport width × layout
  height, the scroll area's own target, which its later pass then
  recomputes as a no-op).
- **Select all** — a button in each group's header, shown **only in Near
  Duplicates mode** (the Duplicates mode keeps exactly one image via the
  exclusive "Keep" radio, so it has no such button). It checks the "Keep"
  check box of **every** image of the group, so all of them are kept —
  via `set_kept`, which records the state for rebuilds and expands the
  "+N more" row when kept images are hidden behind it — and never touches
  the main window's image list. An ignored group's kept state is not
  changed by it (like the action buttons, it never acts on ignored
  groups).
- **Per-group Delete/Move** — each group's header also carries a
  `Delete (n)` and a `Move (n)` button (**both modes**, no per-group
  "Tag as duplicate"), where `n` is the group's current count of
  **non-kept** images (the same targets the global "Other images:"
  buttons use, for this group alone — uncheck all "Keep" boxes to act on
  the whole group). The slots `_GroupCards._on_group_delete` /
  `_on_group_move` compute the group's pair via
  `FindDuplicatesDialog._keeper_pair` (one group's worth of
  `_keeper_targets`, `None` for an ignored group or one that keeps all
  of its images) and call the shared
  `FindDuplicatesDialog._perform_delete` / `_perform_move(pairs,
  group_cards)` — the bodies of the global `delete_others` /
  `move_others` (which are thin wrappers passing `group_cards=None`):
  confirmation, `trash_images` / `move_images_to_folder` on a fresh
  `_image_lookup()`, the optional tag merge (the same "Copy the tags..."
  checkbox; `_merge_tags_by_row` + `_add_tags_by_row`), and
  `_forget_kept_picks` for the acted-on images are identical for both
  scopes. Only the finish differs: `None` runs the existing
  `_finish_destructive_action` (clear all results, reload, "click Scan
  again"); a group runs `_finish_group_action(group_cards, summary)`,
  which (1) drops the group's kept state from the bookkeeping —
  `_record_group_kept(group, set())` **and** `_kept_initialized.discard`
  of the group's key, so a rescan that re-forms the same group re-seeds
  from the remembered picks instead of a stale empty set — (2) removes
  the box in place via `_hide_group_cards` (scroll/focus preserved, the
  other boxes untouched), (3) calls `reload_callback` as the global
  actions do, and (4) sets the status to the summary plus "The remaining
  groups are still shown." (or "No groups are left — click \"Scan\" to
  look again." for the last group, whose removal also disables the global
  action buttons via `_hide_group_cards`). Unlike the global actions, the
  per-group finish keeps the last scan's in-memory state, so the remaining
  groups stay fully usable — every regroup (the "Show ignored" toggle, a
  "Scan" press) re-derives the grouping instead of refusing.
  `_perform_delete` / `_perform_move` record the removed source paths in
  `_pending_removed_paths`: the directory reload (started by the finish
  method) drops them from the model asynchronously and may land before
  *or* after the next regroup. Every regroup heals the set first
  (`_heal_pending_removed_paths` intersects it with the current in-scope
  paths — an entry the reload already dropped is stale: a byte-identical
  file loaded later is a fresh image, and its default state must apply)
  and the regroup excludes the surviving entries, so the removed files
  never resurrect with stale cards, before or after the reload lands. In
  Near Duplicates mode the regroup runs `seed_group` on the scan's own
  neighbor lists and seed ordering (captured by the scan task as
  `_seed_meta` — per compact position the area, size and path of the
  first in-scope copy — so the grouping never depends on the current
  model list), then materializes each group's members against the
  current in-scope images (`_hash_to_images` maps every in-scope content
  hash to its current `Image` copies in model order, excluding the
  pending paths; `_make_group` builds the member dicts from those
  copies): a deleted or moved copy drops out (a move into a subfolder of
  the loaded directory re-enters the group under its new path once the
  reload has added it back), a group left with fewer than 2 images drops
  out, and if the seed's content is gone entirely the first surviving
  member (the original member order) becomes the representative
  (`distance=None`), and the other members' displayed differences are
  re-measured from it — a direct Hamming computation over the scan's
  cached pHash values (`_pair_distance`, the same direct/min-mirror rule
  as the scan's distance pass, so it also covers pairs beyond the
  scanned threshold; the representative's tooltip notes that the members
  were within the threshold of the original representative). The group
  keys are unchanged — they name the seed's
  content hash and the applied threshold, identical to the original
  scan's — so a group's persisted dismissal and kept picks stay attached
  to it across the regroup (a re-formed group re-seeds its kept state
  from the remembered picks). In Duplicates mode the regroup re-filters
  each scanned group's members to the images still in scope and not
  pending removal and drops the groups left with fewer than 2 (a
  per-group delete of a twin pair leaves its keeper alone) — the same
  stale-resurrection fix. The regroup is in-memory only (no file is
  re-read, no database row is touched); its extra cost is one O(n)
  in-scope pass (measured ~6–7 % over the pre-change regroup — a few ms
  at 20k images — the threshold filter and `seed_group` terms are
  unchanged). The button labels, tooltips and enabled state are managed
  by
  `_GroupCards._update_action_buttons` (enabled iff
  `dialog._actions_enabled and not ignored and n > 0`), called from
  `_populate` (the header is built before the kept state is seeded, so
  the construction-time state is not final), `_on_keep_toggled`,
  `set_kept`, `set_group_ignored`, and the dialog's
  `_set_actions_enabled` (which loops the shown groups).
- **The dialog follows the model** — the dialog is application-modal
  (`exec()`'d), so while it is shown the model can only change through work
  that was already in flight: a refresh that started before the dialog
  opened (an in-app delete or F5 pressed just before it) and the directory
  reload the dialog's own destructive action started (the fast-diff refresh
  lands asynchronously). `__init__` therefore connects the model's
  *structural* signals — `rowsInserted`, `rowsRemoved`, `modelReset`, never
  `dataChanged` (which fires for every thumbnail and tag edit) — to
  `_schedule_model_change_update`, which coalesces the burst (a refresh
  emits one `rowsRemoved` per removed file in one synchronous call) into one
  `_apply_model_change` on the next event-loop turn (`QTimer.singleShot(0,
  self, ...)` — the receiver keeps the call scoped to a live dialog): the
  scope count plus `_apply_grouping()` (the in-memory regroup — a no-op
  until a scan has run, and refused — the change stays *pending* — while a
  scan is in flight or the group preview is open: a regroup over a running
  scan's state is meaningless, and the preview holds the shown groups' keep
  widgets, so rebuilding the boxes under it would destroy them. The pending
  change is applied by the scan's finish path (a finished scan over the new
  results, a cancelled/failed one over the last completed scan's state, via
  `_apply_pending_model_change`), or when the preview closes —
  `_show_preview` defers `_apply_pending_model_change` to the next
  event-loop turn, so the regroup does not run inside the click event that
  opened the preview). Without this,
  the displayed groups stayed stale — a file the refresh removed from the
  model still shown in its group — until a "Scan" press or a "Show ignored"
  toggle (and a "Scan" while the model was stale would re-include the gone
  files: the in-scope set is the model snapshot, and the `phash` cache
  serves their hashes without reading the file). An in-place content
  replacement in a refresh is `dataChanged`-only and deliberately out of
  scope — such a group updates on the next "Scan" press. (Moving a file
  into a subfolder of the loaded directory re-adds it — the load is
  recursive — and the regroup legitimately re-materializes its group under
  the new path; the group key names the seed's content, so dismissals and
  kept picks stay attached.)
- **Keep picker** — the whole card is clickable: `_DuplicateCard`
  emits `clicked(bool)` on a left press anywhere on the card except inside
  the thumbnail zone registered via `set_preview_zone` (the argument is
  whether Shift was held), and `_build_card` connects it to
  `_on_keep_card_clicked` (Duplicates mode: checking the exclusive `Keep`
  radio — the per-group `QButtonGroup` does the rest; Near Duplicates mode:
  toggling the `Keep` check box; the card shows a hand cursor over its whole
  area). In Near Duplicates mode a press with Shift held makes that image
  the group's *only* kept image (`group_cards.set_kept({path})` — the
  others' check boxes are unchecked, a no-op when it already is the only
  kept one); in Duplicates mode a plain click already selects exactly one,
  so Shift has no extra effect. A left press on the thumbnail label opens
  the preview and then propagates to the card (a `QLabel` ignores mouse
  presses), where the zone check swallows it — so a thumbnail click never
  changes the kept state.
- **Preview** — clicking a thumbnail opens `_PreviewDialog`, which reuses
  the shared `ImageViewer` with a standalone `_GroupImagesModel` (the
  `Image` via `UserRole`, its `thumbnail` `QIcon` via `DecorationRole` —
  the viewer only ever calls `data(index, role)`) and
  `load_image(index, preserve_view=True)` for zoom-preserving steps through
  the group (the new optional `ImageViewer.load_image` parameter; the
  main-window paths are unchanged). The "Keep this image" button toggles
  the matching card's keep widget (the `(QCheckBox | QRadioButton | None,
  member)` tuples are shared): in Near Duplicates mode a kept image shows
  "✓ Keeping — click to un-keep" and the button un-keeps it, in Duplicates
  mode the checked radio shows "✓ Keeping this image" (disabled). The card
  thumbnails are the list thumbnails (already decoded) smoothly scaled to
  the "Card size" slider's value (50–600 px, persisted in
  `duplicate_card_size`, default 140 — the historical size, visible in
  both modes) when that size fits within the thumbnail's resolution
  (~200 px wide); above it, the file is decoded at the card size in the
  background instead (`_CardPixmapTask`, a fast scaled `QImageReader`
  decode with the Exif orientation applied) and the card shows a
  placeholder until the decode lands. The decode is queued *while the
  card is built*, and the build runs while the group's box is still
  parentless (`_build_group_cards` builds every box before the swap
  inserts it, yielding the event loop in between) — a decode that lands
  inside that window finds no shown card yet (`_update_shown_cards_pixmap`
  only sets the pixmap cache), so the cache is re-applied to the cards
  when the boxes are inserted (`_reapply_decoded_card_pixmap`, called
  from `_show_groups` after the swap and from `_add_group_cards` after
  each insertion): the first paint shows the decoded pixmaps, not the
  placeholders, without any slider interaction. The slider re-sizes the
  shown cards
  in place (debounced ~100 ms), always re-scaling from the *original*
  source. The decoded pixmaps are cached per **content hash** (the
  image's `content_hash`, path only when it is unresolvable — both scans
  exclude unhashed images, so the fallback is defensive) for the current
  size only (a size change or a cleared result drops the stale ones), so
  byte-identical copies share one decode and one cached pixmap; a
  landing refreshes *every* shown card of the content. The cache is
  bounded by a total pixel-byte budget
  (`_CARD_PIXMAP_CACHE_MAX_BYTES` — 2 GiB, checked when a decode
  **lands**, since the cache only grows when decodes land): a landing
  that would overflow it evicts the *oldest* cached entries (the dict
  keeps land order) until it fits, then caches it — **every
  current-generation landing is cached**, which is the invariant the
  re-apply above relies on (a landing that was dropped instead of
  evicted would leave its card on the placeholder forever if it landed
  inside the parentless build window, where `_reapply_decoded_card_pixmap`
  finds nothing for it). An evicted entry's already-shown cards are
  unaffected (their labels hold the pixmap); a rebuild at the same size
  re-decodes it. The eviction loop terminates even if one pixmap
  exceeded the whole budget. At 2 GiB the normal scenario (a full page
  at card size 600 ≈ 1.3 GiB) fits without eviction; eviction is a
  safety valve. Measured: one evicted entry ≈ 0.8 µs, and the
  at-or-below-thumbnail-size path (no decode, no landing) is bit-for-bit
  the old path — the machinery is unreachable there. The card
  row's height and the results container's height are updated as **deltas
  from the current height, never read from a layout's `sizeHint`**: Qt does
  not invalidate a layout's size-hint cache when a child is re-sized, so a
  `sizeHint` read right after re-sizing the labels returns the *previous*
  size's height (the row lands short — the text below the thumbnails
  clipped — until a next apply; a fast drag is exactly one debounced
  apply, so it would stay broken). The row's height is affine in the card
  size with slope 1 (the thumbnail is the only size-dependent card child,
  and its fixed height always corresponds to the labels' current size —
  true at build time, preserved by each apply), so the delta is exact and
  one apply lands on the target. The container is harder: it is managed by
  the widget-resizable `QScrollArea`, whose own layout pass re-reads the
  same stale `sizeHint` and reverts a plain resize (the cache is refreshed
  only as a side effect of a real geometry pass, so the correction lands
  two passes late). The card-size apply therefore *pins* the container's
  height with `setFixedHeight` (a violated size constraint is enforced
  synchronously, and the scroll area's pass `setGeometry` is clamped to
  the pinned value) and releases the pin on the next event loop turn (a
  context-scoped `QTimer.singleShot(0, ...)`, skipped if the dialog dies
  first) — by then the queued resize has refreshed the hint and the
  scroll area's `max(viewport, hint)` math is correct again, including the
  viewport floor a fixed height would override. The `height_delta=0`
  add/remove path keeps the plain hint-based resize: widget add/remove
  does invalidate the layout engine, so the hint is fresh there. In Near
  Duplicates mode the cards and the preview also carry the relation text
  per member
  (`'Representative'`, `'pHash difference: N / 256'`,
  `'mirrored: N / 256'`). If the group is still collapsed behind its
  "+N more" tile, the preview expands it first (the viewer pages through
  and counts the *shown* cards, which are the full set only once expanded):
  the expand re-populates the card row and `setWidget` deletes the previously
  set row, i.e. the widget emitting this very click, so the whole open is
  deferred to the next event loop pass (the dialog is modal, so nothing can
  run in between).
- **Lazy import** — the dialog module (and with it `models.similarity` and
  its numpy import) is imported only in
  `MainWindow.show_find_duplicates_dialog`, never at app startup;
  `imagehash`/scipy are imported only inside the scan worker's compute
  functions, when a cache miss has to be hashed.
- Rendering caps: 100 groups shown at a time ("Show next 100 groups"), 12
  members per group until expanded via a "+N more" tile (its click defers
  the expand to the next event loop pass — the expand re-populates the card
  row and `setWidget` deletes the tile mid-event); cards are built in
  40-card chunks with `processEvents` between.

### Undo/redo and batch operations

- Undo/redo is a **full snapshot** of all images' tags + descriptions
  (`HistoryItem`), capped at 32 entries (`UNDO_STACK_SIZE`). Any batch
  operation must call `add_to_undo_stack(action_name,
  should_ask_for_confirmation)` *before* mutating.
- The canonical batch-operation pattern (see `find_and_replace`,
  `rename_tags`, `delete_tags`, `sort_tags_*`, `move_tags_to_front`, etc. in
  `ImageListModel`):
  1. `add_to_undo_stack(...)` and `_begin_batch_sync()`
  2. Loop over `self.images`, skip images out of scope (`is_image_in_scope`)
  3. Mutate `image.tags` / `image.description`, call `write_image_tags_to_disk`
     for changed images (each save may also refresh the image's duplicate
     copies; while the batch is active those refreshes are deferred instead of
     each emitting their own `dataChanged`)
  4. `_finish_batch_rows(changed_rows)` combines the changed rows with the
     deferred duplicate-sync rows, then emit
     `dataChanged(self.index(min), self.index(max))` **once** over them
- `Scope` (`ALL_IMAGES` / `FILTERED_IMAGES` / `SELECTED_IMAGES`) and `Location`
  (`CAPTIONS` / `DESCRIPTIONS`) are defined in `image_list_model.py` and used
  by the dialogs.
- Single-image edits flow through `update_image_tags` /
  `update_image_description` (both persist to disk) or via the tag editor's
  `QStringListModel` signals wired in `MainWindow.connect_image_tags_editor_signals`.
  **The save happens before `dataChanged` is emitted** — listeners may read
  the storage, so it must already reflect the new values.
- `MainWindow.on_image_data_changed` is the **only** `dataChanged` handler
  (direct, same-thread connection) and consumes the model's pending flags:
  - thumbnail-only change (only `DecorationRole`) → do nothing (thumbnails
    change for every image; keep this check working);
  - `_pending_description_only` (set by `update_image_description`) → neither
    recount nor suggestion refresh;
  - `_pending_tag_delta = (old_tags, new_tags)` (set by `update_image_tags`)
    and/or `_pending_sync_deltas = [(old_tags, new_tags), ...]` (set by
    `on_batch_save_finished` for the copies its completed save synced, and
    by `update_image_tags` for the copies a single-image save refreshed —
    the latter sets **both** flags for the same emission) →
    `TagCounterModel.apply_tag_delta(old, new)` for the delta and for
    **each** pair (incremental) + `update_tag_suggestions()`, with **no**
    full recount and **no** `_cached_database_tag_names` invalidation (the
    names the save wrote are the loaded images' tags, which the counter
    holds);
  - otherwise (multi-row batch/undo, or no flag) → full `count_tags(images)`
    + drop `_cached_database_tag_names` + `update_tag_suggestions()`.
  Then it reloads the tag editor if the current image changed. **Do not add a
  second `dataChanged` handler** — the flags are consumed here exactly once.

### Filtering (Images pane)

- `FilterLineEdit.parse_filter_text()` (`taggui/widgets/image_list.py`) uses a
  pyparsing `infix_notation` grammar to produce a list AST, e.g.
  `['tag', 'cat']`, `['NOT', [...]]`, `[left, 'AND', right]`. Precedence is
  NOT > AND > OR. Quoted strings support `\\` escapes; `\*`/`\?` escape
  wildcards (translated to `[*]`/`[?]` for `fnmatch` in
  `replace_filter_wildcards`).
- Evaluation is the recursive `does_image_match_filter` in
  `taggui/models/proxy_image_list_model.py`. Prefixes: `tag:`, `caption:`,
  `desc:`, `name:`, `path:`, and numeric `tags:=n`, `chars:>=n`,
  `tokens:<n` (operators `= == != < > <= >=`).
- The `tokens:` filter and the tag editor's token counter both use the bundled
  CLIP ViT base patch32 tokenizer (see below) and subtract 2 tokens for BOS +
  newline.

### Image list sorting (fork)

The Images pane has a "Sort by" row (below the Selection mode row,
`taggui/widgets/image_list.py`): a combo over the nine `ImageListSortBy`
fields (`utils/enums.py`) plus an ascending/descending button. Both are
persisted (`image_list_sort_by`, default `'Path'`; `image_list_sort_order`,
default `'Ascending'`) and applied live — a change re-sorts the loaded list
immediately and restores the current image and the whole selection by path
afterwards (rows the current filter hides are skipped). The restore is
independent per image: the current image is brought back even when it is not
part of the selection (a Ctrl+click leaves the current index on a
deselected row), and when there is no current image at all the current index
lands on the topmost restored selected row — the selection is never dropped
just because the current image cannot be found among it. The combo stores
the enum value as item data; the display labels differ from the values
(`'Modified'` for `'Modified time'`, `'Created'` for `'Created time'`,
`'Image resolution'` shown as `'Resolution'`, `'Description length'` as
`'Description'`), so the items are added one by one with `addItem` —
`SettingsComboBox.addItems` would persist and restore the *display text*,
which would not match the stored values. A stored value with no matching
item falls back to `Path`.

- **Keys** (`ImageListModel._build_sort_key`): case-sensitive, and the
  image's `Path` is the tie-break of every field (two loaded images always
  have different paths, so the order is total). `Path` = the `Path` object
  itself (parts comparison — exactly the directory scan's `sorted()` order,
  which the load-time fast path below relies on); `Name` = `path.name`
  (deliberately not `casefold`'d, unlike taggui-plus); `Modified` /
  `Created` = `st_mtime_ns` / `st_ctime_ns` (one `os.stat` per path per
  sort pass, memoized in the key builder; a path that cannot be stat'ed
  sorts as the oldest / smallest file); `File size` = `st_size`;
  `Resolution` = `width * height` (0 when the dimensions are unknown);
  `Tag count` = `len(image.tags)`; `Token count` = the CLIP token count of
  the tags joined by the tag separator (the `tokens:` filter convention,
  2 subtracted for BOS + newline); `Description` = `len(image.description)`.
- **Load-time fast path**: the scan produces `Path`/`Ascending` order, so
  `on_directory_loaded` skips the whole sort pass for the default (no keys,
  no `sorted()` call, no identity check, no model reset). Any other
  persisted sort is applied once at the end of the load with one
  `beginResetModel`/`endResetModel` (the duplicate positions are fixed
  inside it so the reset paints the final `n/k` badges, the `_path_to_row`
  map and the in-flight thumbnail tasks are re-keyed afterwards, and the
  position-based undo/redo history is cleared — exactly as a load or a
  refresh does). `sort_images` (the widget's path) additionally discards
  the sort while a load is in flight.
- **`Token count` defers to a worker thread**: the counts are cached per
  path together with the caption text they were computed from, so a
  re-sort recomputes only the entries whose tags changed (no invalidation
  at the edit sites). When a count is missing, `TokenCountTask` (the repo's
  `QThreadPool` + registry + generation pattern) computes the missing ones
  on `directory_load_thread_pool` and the sort is applied by
  `on_token_counts_ready`, which emits `token_sort_ready` with a bool
  payload: True when the re-application reordered the list (it then reset
  the model and cleared the view's selection, so the image list restores
  the selection it captured when the sort was requested unconditionally),
  False otherwise (the rows stand; the restore runs only if the user did
  not change the selection while the counts were computing). A caption the
  tokenizer raises on is caught per caption inside the task (an uncaught
  exception on a `QThreadPool` worker aborts the process) and cached with
  a zero count like an empty caption, so the sort completes instead of
  re-requesting the same captions in a loop; it is recomputed when the
  caption text changes. A load whose
  sort is deferred reorders after `MainWindow.on_directory_loaded` has
  selected its pending row, so that slot arms the image list's restore via
  `arm_pending_sort_restore` (a queued `counts_ready` can only be
  delivered after the slot returns, so the arm always precedes it).
  `load_directory` bumps the generation (and
  clears the cache), so a task from the previous list is discarded. The
  model's tokenizer is set by `MainWindow` via `set_tokenizer` (the same
  instance as the `tokens:` filter and the tag editor counter, constructed
  before the model); until it is set the field counts every image as zero.
- **Refresh**: `apply_refresh_result` appends newly added files as ONE
  batched row insertion (previously one insertion per image), rebuilds
  `_path_to_row`, and prunes the token cache of the removed paths. With
  the default sort the appended files stay at the end until an explicit
  sort; otherwise `MainWindow.on_refresh_complete` re-applies the sort
  when rows changed (a content change can move a `Resolution` /
  `Tag count` / `Token count` / `Description` sort), and the selection
  restore happens inside `apply_current_sort`.
- Known limitations (taggui-plus parity): in-app tag/description edits do
  not re-sort (the token cache's stored text makes the next explicit
  `Token count` sort correct); "Created time" is `st_ctime` (the
  inode-change time on Linux, not the file's origin); a sort click while a
  load is in flight is a no-op.

### Token counting

- The Stable Diffusion token counter uses the **CLIP ViT base patch32
  tokenizer** from the `clip-vit-base-patch32/` directory at the repo root,
  loaded in `MainWindow` with
  `AutoTokenizer.from_pretrained(get_resource_path(Path('clip-vit-base-patch32')))`.
  `get_resource_path` (`taggui/utils/utils.py`) handles the PyInstaller
  `sys._MEIPASS` temp dir — keep using it for bundled resources.
- `MAX_TOKEN_COUNT = 75` in `taggui/widgets/image_tags_editor.py`; the label
  turns red above it. This is the same tokenizer the `tokens:` filter uses.

### Settings

- All persistent settings are QSettings with organization/application
  `('taggui', 'taggui')` (`get_settings()` in `taggui/utils/settings.py`).
- `SettingsBigCheckBox`, `SettingsComboBox`, `SettingsSpinBox`,
  `SettingsDoubleSpinBox`, `SettingsLineEdit`, `SettingsPlainTextEdit`
  (`taggui/utils/settings_widgets.py`) auto-persist their value to QSettings
  under a string key. Defaults are declared either inline (widget
  constructor) or in `DEFAULT_SETTINGS` in `utils/settings.py`.
- The auto-captioner's per-model settings (prompt, device, seed, temperature,
  ...) are also persisted this way, keyed by the widget key strings in
  `auto_captioner.py`.
- Auto-captioning, llama-server backend (fork): `llama_server_path`
  (`''` default = look the `llama-server` binary up on the PATH) — the
  binary for the models that run through a llama-server subprocess
  (Qwen4; see "Class hierarchy for models"). It has a Settings-dialog row
  next to the models directory; it is read when a model is loaded, so no
  restart is needed (no restart warning is connected to it).
- Storage (fork): `storage_backend` (`'sqlite'` default, or `'text'`) and
  `database_path` (`''` default = the platform default location, see
  "Storage backends and the database"). Both are managed by the Settings
  dialog (`taggui/dialogs/settings_dialog.py`), which emits
  `storage_backend_change_requested` / `database_changed_requested` so
  `MainWindow` can confirm/migrate/reload — the dialog itself only edits
  settings; the switching logic lives in `MainWindow._apply_storage_backend`
  and `on_database_changed`.
- Find Duplicates dialog (fork): `duplicate_scan_scope`,
  `duplicate_keep_rule`, `duplicate_merge_tags`, `similarity_mode`
  (`'Duplicates'` / `'Near Duplicates'`), `similarity_phash_max_distance`
  (6), `similarity_match_mirrored` (False), `similarity_show_ignored`
  (True) — see "Find Duplicates dialog".
- Image list sorting (fork): `image_list_sort_by` (`'Path'` default) and
  `image_list_sort_order` (`'Ascending'` default) — the "Sort by" row in
  the Images pane; see "Image list sorting".
- Resolution badge (fork): `image_list_show_resolution_badge` (True),
  `image_list_resolution_badge_font_size` (10) and
  `image_list_resolution_badge_transparency` (55) control the 'WxH'
  overlay painted on the bottom-left corner of each thumbnail in the
  Images pane (`ImageListItemDelegate` in `widgets/image_list.py`). Unlike
  the image width, they are applied **live** from the Settings dialog:
  the dialog emits `image_list_resolution_badge_settings_changed`, which
  `MainWindow.refresh_image_list_resolution_badge_style` routes to
  `ImageListView.refresh_resolution_badge_style` (delegate update +
  viewport repaint) — the same mechanism as the grid page/count overlay.
- Settings that require a restart (font size, tag separator, image width, file
  formats, autocomplete, models directory) show a warning in the Settings
  dialog; new restart-required settings should too.

## The auto-captioning subsystem

This is the most complex part and was recently refactored to run models in a
separate **subprocess**. Read `dev_local/architecture.txt` if present — it
describes the *older* in-thread design.

### Runtime architecture

1. `AutoCaptioner` (a `QDockWidget`) owns a `ModelSubprocessManager`
   (`taggui/auto_captioning/model_subprocess_manager.py`).
2. On "Start Auto-Captioning", `AutoCaptioner.generate_captions()` builds the
   `caption_settings` dict (see below) and starts a `CaptioningThread` (QThread).
3. `CaptioningThread.run_captioning()` first emits
   `clear_console_text_edit_requested` (the console is cleared *before* the
   possibly long model load, so no stale output from a prior run is visible),
   then calls
   `manager.ensure_model(caption_settings, models_directory_path, tag_separator, ...)`:
   - The manager uses a **`spawn`** multiprocessing context (mandatory for CUDA;
     `fork` after CUDA init is unsafe).
   - If a live worker exists and the config signature
     `(model_id, device, load_in_4_bit, gpu_index)` is unchanged, it reuses it
     and just queues `('update-settings', caption_settings, tag_separator)`.
   - Otherwise it kills the old process (freeing its VRAM) and spawns a new one
     running `run_worker` (`model_worker.py`), then blocks on the response queue
     until `('loaded',)`, `('load_error', ...)`, or the process dies.
4. Per image, the thread queues `('caption', payload)` with
   `payload = {'path': str, 'tags': list, 'description': str}` and waits for
   `('caption', caption, console_output)`.
5. For each result, `CaptioningThread` computes new tags/description based on
   the `caption_position` setting (`add_caption_to_tags` /
   `add_caption_to_description` in `captioning_thread.py`) and emits
   `caption_generated(str, str, list)` — **(path, description, tags)** —
   which `MainWindow.on_caption_generated` re-resolves to its row by path
   (the connection is queued, so the list may have shifted since the thread
   read the image, and the image may have left the list entirely — a gone
   image is skipped instead of writing through a stale index) and routes to
   `update_image_description` (a truthy description — the typed signal
   delivers `None` as `''`) or `update_image_tags`, then reloads the tag
   editor.

**Worker protocol** (queues of tuples, in `model_worker.py` /
`model_subprocess_manager.py`):
- Requests: `('caption', payload)`, `('update-settings', caption_settings, tag_separator)`, `('shutdown',)`.
- Responses: `('log', text)`, `('loaded',)`, `('load_error', msg)`, `('caption', caption, console_output)`, `('caption_error', msg)`, `('fatal', traceback)`, `('exiting',)`.
- The worker redirects its `sys.stdout`/`stderr` into the response queue as
  `('log', ...)` messages, so model-load logs and prints land in the
  Auto-Captioner console. The *main* thread's `CaptioningThread` also acts as a
  stdout/stderr sink (`write`/`flush`/`isatty`) and `AutoCaptioner` redirects
  `sys.stdout` to it while a run is in flight (restored on `finished`).
- `AutoCaptioner.update_console_text_edit` treats a bare `\x1b[A` (ANSI cursor
  up) as "replace the last console block" — this is how progress-style output
  is de-duplicated.

### Designed but unimplemented: cancel that keeps the model warm

Canceling currently terminates the worker, so the next run pays a full model
reload (see "Cancel semantics" in Gotchas). The designed alternative
interrupts an in-flight generation *in-process* and keeps the worker/model
warm. Deferred to a separate branch: it touches the core captioning path, and
the llama streaming path cannot be exercised on a machine without CUDA + a
GGUF model. Findings below were verified against the installed
`transformers` 5.19.0 and `llama-cpp-python` 0.3.36 **sources**:

- **transformers:** `generate()` accepts `stopping_criteria` (polled at every
  decoding step) — a criterion returning `WorkerContext.is_canceled` stops
  generation within one token. Low risk.
- **llama.cpp:** call `create_chat_completion(stream=True)` — it is a lazy
  generator (generation only advances while iterated). Accumulate
  `chunk['choices'][0]['delta']['content']` (first chunk is
  `delta={'role': 'assistant'}`, last chunk has `finish_reason` set and an
  empty `delta`), check the cancel flag per chunk, and `.close()` the
  iterator to deterministically stop the `Llama.generate()` loop. **Avoid
  `llama_set_abort_callback`**: `Llama.eval()` ignores `llama_decode`'s
  abort return value (2), and `Llama.generate` then `sample()`s on a
  half-computed context — undefined behavior.
- **Worker protocol:** add a `('canceled',)` response. `model_worker.py`
  checks `ctx.is_canceled` after `generate_caption` and sends it instead of
  `('caption', ...)` (both backends' `generate_caption` return a partial
  caption on cancel — discard it). `ModelSubprocessManager.caption()` raises
  a dedicated exception; `CaptioningThread` treats it as a clean stop (no
  `is_error`).
- **Event lifecycle:** `cancel()` would then only set the `mp.Event` (drop
  the terminate for the loaded-model case), and the event **must be cleared
  on spawn and on the reuse path** — otherwise the first image of the next
  run is instantly "canceled".
- **Cancel during model load** cannot be interrupted in-process (the worker
  is blocked inside the library load): either accept the wait (the run ends
  right after `('loaded',)` via the existing `is_canceled` check) or keep
  process termination for that phase only.

Files to touch: `llama_captioning_model.py` (streaming + accumulation +
cancel check; keep the `remove_tag_separators` post-processing),
`transformers_captioning_model.py` (`stopping_criteria` on `generate()`),
`model_worker.py`, `model_subprocess_manager.py`, `captioning_thread.py`.
`WorkerContext.is_canceled` already exists and is the worker-side hook.

### Class hierarchy for models

```
AutoCaptioningModel (ABC; auto_captioning_model.py)
├── TransformersCaptioningModel (transformers_captioning_model.py)
│   ├── Florence2 / Florence2Promptgen
│   ├── Joycaption, Kosmos2, Llava1Point5, LlavaLlama3, LlavaNext*
│   ├── Moondream1 / Moondream2
│   ├── Phi3Vision
│   ├── WdTagger   (ONNX Runtime, not actually transformers — see below)
│   └── PixAiTagger (torch ViT-Det classifier — see below)
├── LlamaCaptioningModel (llama_captioning_model.py)
│   ├── Gemma4
│   └── Qwen38
└── LlamaServerCaptioningModel (llama_server_captioning_model.py)
    └── Qwen4   (llama-server subprocess backend — see below)
```

- `get_model_class(model_id)` in `models_list.py` dispatches by **substring
  matching on the lowercased model id**; order of the `if` chain matters
  (e.g. `llava-v1.6-34b` is matched before `llava`). Unknown ids fall back to
  the generic `TransformersCaptioningModel`.
- The `MODELS` list (same file) is what populates the model combo box. For the
  llama models the listed ids are *display* ids; the actual GGUF repos live in
  each class (`get_model_repo_id`), e.g. `llmfan46/gemma-4-31B-it-uncensored-heretic-GGUF`.
- Local models: the combo box is editable; directories found under the
  `models_directory_path` setting (containing `config.json` for transformers
  models or `selected_tags.csv` for WD Tagger) are listed automatically. Inside
  `load_processor_and_model`, if `<models_dir>/<model_id>/config.json` (or
  `selected_tags.csv`) exists, `model_id` is rewritten to the local path.
- `WdTagger` subclasses `TransformersCaptioningModel` for reuse but overrides
  almost everything: `get_processor()` returns `None`, the model is an
  ONNX `InferenceSession` (`WdTaggerModel`), images go through
  RGBA→white-background→square-pad→resize→float32→channel-reversed numpy
  preprocessing, rating tags (category `9` in `selected_tags.csv`) are dropped,
  and `show_probabilities` only changes the console output. GPU use requires
  `onnxruntime-gpu` (CUDAExecutionProvider).
- `PixAiTagger` (fork addition, `models/pixai_tagger.py`) is a plain image
  **classifier** (ViT-Det, loaded via `AutoModel` with `trust_remote_code`),
  not a text-to-text model: no prompt, `generate_caption` runs
  `model(pixel_values).sigmoid()` over all tags. A tag is kept when its
  probability is **strictly greater** than its category's threshold (the
  per-category user setting, else the model's `category_best_threshold`, else
  0.0; categories come from the config's `tags_split` ranges) — see
  `_pixai_thresholds` (cached in `_pixai_thresholds_cache`, rebuilt on
  `update_caption_settings`). Tag names get underscores → spaces (kaomoji in
  the `KAOMOJIS` set kept as-is). `load_model` must call `model.to(device)`
  after `from_pretrained`: the RoPE `freqs_cis` buffers are non-persistent and
  would otherwise stay on the CPU, crashing the forward pass.
- **Both taggers share the vectorized post-processing**
  `select_top_tags(probabilities, keep, tag_names, max_tags)` in
  `wd_tagger.py` (numpy boolean mask + stable `np.argsort` descending, ties in
  tag order). The rating/exclude name→index maps are precomputed in
  `__init__`/`load_model`. This was the "Fix 1" perf work — see
  "Performance notes".
- **The llama models (Gemma4, Qwen38)**: `get_llama_kwargs()` and
  `get_template_variables()` are instance methods on
  `LlamaCaptioningModel` that build their values from the `llama_settings`
  section of `caption_settings` via `auto_captioning/llama_settings.py` —
  they are not per-model overrides anymore (per-model differences are the
  `supports_reasoning_effort` / `thinking_end_token` class attributes and the
  `get_setting_groups` override; see "llama.cpp model-load and thinking
  settings").
- **Qwen4 runs through a `llama-server` subprocess**
  (`llama_server_captioning_model.py`, fork addition): no released
  llama-cpp-python supports the Qwen4 architecture (llama.cpp merged it on
  2026-12-03; llama-cpp-python 0.3.38 — the latest release — predates it
  and ships no CUDA wheels), so the model runs a `llama-server` binary (a
  llama.cpp build from December 2026 or newer) inside the same worker
  process and talks to it over loopback HTTP (`/v1/chat/completions`). The
  module never imports `llama_cpp`, and the manager/thread architecture
  absorbs it unchanged. The binary is resolved in order: the
  `llama_server_path` setting, the managed `bin/llama.cpp/` folder
  (`install.py` downloads a pinned build — searched through the repo-root
  `llama_runtime` module, loaded by file location), then the PATH; the
  build number is verified against the minimum (b13171, when Qwen4 support
  landed) before the server launches. The server listens on loopback with
  a random per-startup API key (a Bearer header; masked in the console).
  The load settings (`n_ctx`, `n_gpu_layers`, `kv_cache_type`) are server
  flags — already covered by `_config_signature` — and so is the n-gram
  table choice (the linked second shard changes at load time); the
  thinking control is per-request (`get_thinking_fields`, also not in the
  signature): Qwen4 sends the top-level `reasoning_effort` body field its
  model card documents (verified against b13171's `common/chat.cpp`), not
  `chat_template_kwargs`, and has no thinking checkbox — the effort value
  alone controls thinking (`off` = no thinking block). The model's
  n-gram table must sit next to the model file as its second GGUF shard
  (`...-00002-of-00002.gguf`): the download path links the chosen size
  there (`ensure_second_shard`, never copied — a symlink where allowed, a
  hard link where Windows denies the symlink privilege — the
  `llama_ngram_table` setting, BF16 default ~41 GB the card recommends or
  Q8_0 ~22 GB the smaller download; a changed choice re-links the table —
  `ngram_table` joins `_config_signature`, so the change spawns a fresh
  worker whose load re-links it, instead of the reuse path leaving the running
  old table); local mode expects the already-renamed file (LM Studio's
  documented flow — a placed real file at the target is never touched). The
  image-token budget (`--image-min-tokens 1024 --image-max-tokens 4096`) is
  a class constant for now. TODO: switch back to the in-process backend when a
  llama-cpp-python release with Qwen4 support ships CUDA wheels — the
  module docstring carries the switch recipe.

### Lazy startup (per-captioner imports)

The heavy ML libraries are never imported at app startup:

- `models_list.py` (imported by `widgets/auto_captioner.py` to populate the
  combo box) exposes only the string `MODELS` list. `get_model_class`
  imports each model class inside its dispatch branch, and
  `get_setting_groups(model_id)` returns the group-set constants from
  `settings_group.py` **without importing any class** — it must mirror
  `get_model_class`'s dispatch exactly (same precedence).
- The settings form also imports `auto_captioning/llama_settings.py` at
  startup (the KV cache type names, the per-model defaults and the
  reasoning-effort values for the llama rows): it is pure Python (no
  `llama_cpp`), so it is safe there and is covered by the tier-0
  import-isolation test.
- `transformers_captioning_model.py` keeps `torch`/`numpy` at module top but
  defers `transformers` into the methods that use it, and resolves
  `transformers_model_class` lazily via
  `getattr(type(self), 'transformers_model_class', None)` — it must never be
  defined (or imported) at class-definition time, or the whole transformers
  stack leaks into the non-transformers backends that subclass this base.
- The token counter does not use `transformers.AutoTokenizer`:
  `utils/clip_tokenizer.py` (`ClipTokenizer`) tokenizes the bundled
  `clip-vit-base-patch32/` vocab + merges with the Rust `tokenizers` library
  (byte-identical ids).
- `llama_captioning_model.py` imports `llama_cpp` at module top — acceptable
  because the module is only imported when a llama model is selected (see
  the `llama-cpp-python` RPATH gotcha below).
- `llama_server_captioning_model.py` (the Qwen4 backend) never imports
  `llama_cpp` (it drives the `llama-server` binary over HTTP), and its one
  heavy dependency (`huggingface_hub`, the download path) is imported
  inside the download function; it also loads the repo-root
  `llama_runtime.py` (stdlib only) by file location when resolving and
  version-checking the binary — so `models/qwen_4.py` is safe to import
  from the dispatch branch (the tier-0 import-isolation test covers it).

Net effect: a browsing/tagging session loads none of `torch`/`transformers`/
`onnxruntime`/`llama_cpp`, and each captioner loads only its own backend
(WD Tagger: `onnxruntime`, not `transformers`; PixAi: `transformers`+`torch`;
llama: `llama_cpp`; Qwen4: none — the `llama-server` binary is a separate
process). Launch went from 3.36 s to 0.22 s
(`dev_local/perf_lazy_launch_report.md`).

**If you add a model:** register the id in `MODELS`, add a branch to
`get_model_class`, and mirror it in `get_setting_groups` — do not import
model classes at module scope in `models_list.py` or `auto_captioner.py`.
For a model that runs through the `llama-server` binary, subclass
`LlamaServerCaptioningModel` instead of `LlamaCaptioningModel` (see
`models/qwen_4.py`): same recipe, plus the n-gram/second-shard hooks
(`get_ngram_file_name` / `get_second_shard_file_name`) and the
`llama_settings` defaults + effort values — no `llama_cpp` involved.

### The caption_settings dict contract

`CaptionSettingsForm.get_caption_settings()` in `auto_captioner.py` is the
single canonical settings structure passed to model constructors and to
`update_caption_settings()`. Top-level keys: `model_id`, `prompt`,
`caption_start`, `caption_position`, `device`, `gpu_index`, `load_in_4_bit`,
`remove_tag_separators`, `bad_words`, `forced_words`, `seed`,
`generation_parameters` (nested: `min_new_tokens`, `max_new_tokens`,
`num_beams`, `length_penalty`, `do_sample`, `temperature`, `top_k`, `top_p`,
`repetition_penalty`, `no_repeat_ngram_size`), `llama_settings` (nested,
llama.cpp models only — `n_ctx`, `n_gpu_layers`, `kv_cache_type`,
`enable_thinking`, `reasoning_effort`, `ngram_table` (Qwen4 only — the
n-gram table size); see "llama.cpp model-load and
thinking settings" below) and `wd_tagger_settings` (nested:
`show_probabilities`, `min_probability`, `max_tags`, `tags_to_exclude`).

**If you add a key, update:** the form's `get_caption_settings()`, the
concerned model's `__init__` *and* `update_caption_settings`, and register a
UI row with a `SettingGroup` if it should be user-visible.

### Per-model settings UI (SettingGroups)

- Each model class declares `get_setting_groups() -> set[SettingGroup]`
  (class method). `CaptionSettingsForm.show_settings_for_model` shows/hides
  each registered form row based on whether its `SettingGroup` is in the set.
  Rows with `group=None` (model, caption position) are always visible.
- `SettingGroup` (`settings_group.py`) carries a label and an
  `is_advanced` flag; advanced groups are hidden behind the
  "Show Advanced Settings" button.
- The `load_in_4_bit` row is additionally hidden unless device == GPU and
  bitsandbytes is importable (`BITSANDBYTES_AVAILABLE`).
- The llama.cpp rows: `LLAMA_GROUPS` adds `N_CTX`, `GPU_LAYERS`,
  `KV_CACHE_TYPE` (all advanced) and `ENABLE_THINKING` (basic);
  `QWEN38_GROUPS = LLAMA_GROUPS | {REASONING_EFFORT}` (basic) is what
  `Qwen38.get_setting_groups()` returns and what `models_list` dispatches
  to for qwen ids — the Qwen 3.8 chat template takes a `reasoning_effort`
  variable, the Gemma 4's does not. `QWEN4_GROUPS =
  (LLAMA_GROUPS - {ENABLE_THINKING}) | {REASONING_EFFORT, NGRAM_TABLE}`:
  Qwen4 has **no thinking checkbox** (its effort list includes `off`, so
  the effort row alone is the thinking control) and adds the `NGRAM_TABLE`
  choice (basic). See "llama.cpp model-load and thinking settings" below.

### llama.cpp model-load and thinking settings

The llama backend's settings live in the `llama_settings` section of
`caption_settings` and in `auto_captioning/llama_settings.py` (pure Python
— no `llama_cpp` import — so the settings form can use it at app startup,
and the tier-0 import-isolation test covers it):

- **KV cache quantization** (`kv_cache_type`): `KV_CACHE_TYPES` maps the
  combo box names to `ggml_type` ints (`F16: 1, Q4_0: 2, Q5_1: 7,
  Q8_0: 8` — the `type_k`/`type_v` arguments of `Llama.__init__`); the
  default is `Q8_0`, and `flash_attn` is always on (the quantized types
  require it).
- **Per-model defaults** (`get_llama_defaults`, mirroring
  `get_model_class`'s dispatch without importing a class): Gemma 4 →
  `n_ctx` 4096 (8192 OOMs — its sliding-window layers fall back to a
  full-size KV cache) and 60 layers; Qwen 3.8 → 8192 and 64 main layers
  (the MTP/nextn layer is allocated separately by libllama); Qwen4 → 8192
  (the worst case fits: image tokens ≤ 4096 + prompt + `max_new_tokens`
  2048; only the 10 sparse-attention layers use KV) and 40 layers (the MTP
  layer is not counted — speculative decoding is not used); unknown ids
  → the `DEFAULT_LLAMA_SETTINGS` `n_ctx` (4096) and no layer count (the
  form then caps the GPU-layers row at `UNKNOWN_GPU_LAYERS_MAX`). The
  context default is applied to the form *without persisting it* while
  the QSettings key `llama_n_ctx` is absent (it follows the selected
  model); a user-set value is persisted and kept across models. The
  GPU-layers row is a **slider** (`GpuLayersSlider`, local to
  `auto_captioner.py`) from 0 layers (the model stays on the CPU) up to
  the selected model's layer count, with the **top position meaning
  "All"** (−1 — every layer offloaded to the GPU, llama.cpp's
  `n_gpu_layers` convention; the installed llama-cpp-python maps −1 to
  `0x7FFFFFFF` internally). A value label beside the slider shows
  "All" / the count (QSlider has no `specialValueText`). The *persisted*
  value is the **setting** (−1 or a count) — **not the slider
  position**: the top position's meaning changes with the model's layer
  count, so persisting a raw position would silently change the value
  when the model changes. A stored count above a new maximum is clamped
  and the clamp persisted (like any other user change); the −1 "All"
  value is never affected. `QSettings.value(key, type=int)` returns `0`
  — not `None` — for a missing key in the installed PySide6, so "unset"
  is detected with `contains()`.
- **Thinking** (`enable_thinking`, off by default): passed to the GGUF
  chat template as a Jinja variable. The template variables reach the
  render through `LlamaVisionChatHandler.template_variables`
  (`__call__` injects them with `kwargs.setdefault`). **They are updated
  in place on the worker-reuse path** — `update_caption_settings`
  replaces `self.processor.template_variables`, and `Llama` looks its
  `chat_handler` up dynamically on every `create_chat_completion` (the
  handler re-renders the template with its current variables per call) —
  so `enable_thinking`/`reasoning_effort` are deliberately **not** in
  `_config_signature`; `n_ctx`/`n_gpu_layers`/`kv_cache_type` are
  `Llama` constructor arguments and **are**. The llama-server backend
  sends the same settings per request instead — as body fields from
  `get_thinking_fields` (chat-template variables by default, a top-level
  `reasoning_effort` for Qwen4) — so they are outside `_config_signature`
  there too.
- **Reasoning effort** (`reasoning_effort`): the accepted values are
  **per model** (`get_reasoning_efforts`, mirroring the dispatch without
  importing a class): Qwen 3.8 → `xhigh`/`medium`/`low` (its template's
  default; **not** the OpenAI low/medium/high set); Qwen4 →
  `xhigh`/`high`/`low`/`off` — **no `medium`**, and its template raises on
  anything else. The in-process template path passes the effort only while
  thinking is on (the template reads it in the thinking branch —
  conflict-safe); `build_template_variables` falls back to `xhigh` for a
  value the model's list does not contain (the safety net behind the
  combo). Qwen4 is the exception on the server backend: its effort is
  sent as the **top-level `reasoning_effort` body field** its model card
  documents, and the effort alone controls thinking (`off` = no thinking
  block — which is why Qwen4 has no thinking checkbox row), with the
  model's card default `high` while unset (`get_reasoning_effort_default`;
  TODO: verify the values against the GGUF's embedded template on the
  first real run — an earlier template check disagreed with the card,
  which is authoritative). The form's combo items follow the selected
  model (`_update_reasoning_effort_items`): a persisted value the new
  model does not accept — and the unset state (detected with
  `settings.contains()`, since a missing key reads back as the default) —
  shows the **per-model default** **without persisting it** (the stored
  value survives for the model that accepts it); the repopulation runs
  under blocked signals. The effort row stays **enabled** for models whose
  list includes `off` (`_sync_reasoning_effort_enabled` — for Qwen4 the
  row IS the thinking control, re-synced on model switch); the other
  models' rows follow the thinking checkbox.
- **Thinking-block splitting** (`split_thinking_block`): the model's
  thinking block ends with a per-model token that the tokenizer renders
  as literal text in the completion (`thinking_end_token` class
  attribute: Qwen 3.8 `</think>`, Gemma 4 `<|channel|>`).
  Qwen 3.8's block start tag (<think>, tokenizer ID
  248068) is emitted by the chat template into the prompt, so
  the completion contains only the end tag (ID 248069).
  `generate_caption` splits the completion at the token's *last*
  occurrence: the thinking is the text before it, the caption the text
  after it (both stripped). The per-image console output shows the
  thinking (when there is any) followed by the caption, but only the
  caption is saved. When nothing follows the token — the generation was
  most likely cut off by the maximum token count — the caption is empty
  and nothing is saved (an empty caption is a no-op for the tags and the
  description); the console shows the thinking plus a note. When the
  token is absent the whole text is kept as the caption (the model may
  legitimately skip the block) and a note flags the ambiguity when
  thinking was on (a generation cut off inside the block).
  The two Qwen models share one end token (verified against the Qwen 4
  chat template): `llama_settings.QWEN_THINKING_END_TOKEN` carries it
  built from parts — never write the marker literally in new code or
  tests (it collides with markup the tooling around this repo processes;
  `tests/test_llama_settings.py` builds it from parts too and checks it
  against the Qwen 3.8 class attribute via AST, without importing the
  heavy backend). The llama-server backend splits the same way
  (`split_server_response`, preferring the server's `reasoning_content`
  when its reasoning parser extracted the block).
- **Adding a llama model**: besides the usual recipe steps, give it an
  entry in `llama_settings._GEMMA4_DEFAULTS`/`_QWEN38_DEFAULTS` style
  (the per-model `n_ctx` + layer-count dict) and the dispatch in
  `get_llama_defaults` (keep it in sync with `get_model_class`), and set
  `thinking_end_token` if its template has a thinking block. If its
  template takes a `reasoning_effort` variable with a value set that
  differs from the shared one, add it to `get_reasoning_efforts` too
  (the form's combo follows it), and to `get_reasoning_effort_default`
  if its default differs (Qwen4: `high`). For a `llama-server` backend
  model (no llama-cpp-python support yet), subclass
  `LlamaServerCaptioningModel` and add the n-gram/second-shard hooks; if
  its thinking control is not the `enable_thinking` checkbox (Qwen4: the
  effort body field), override `get_thinking_fields` and
  `thinking_enabled`.

### Prompt handling

- Template variables `{tags}`, `{name}`, `{directory}`/`{folder}` are
  substituted per image in `AutoCaptioningModel.replace_template_variables`
  (escape braces with `\{` `\}`).
- `get_image_prompt` uses the user prompt if set, else
  `get_default_prompt()`, then passes through `format_prompt()` — the standard
  extension point where each model family applies its chat template (see
  `format_prompt` implementations in `models/*.py`).
- Post-processing: `get_caption_from_generated_tokens` (transformers backend)
  strips the echoed prompt and prepends `caption_start`; both backends then
  apply `remove_tag_separators` (replacing `self.context.tag_separator` with a
  space). The llama backend does this at the end of
  `LlamaCaptioningModel.generate_caption` (it has no `caption_start`).
- `bad_words` / `forced_words` (transformers only): comma-separated (escape
  commas with `\,`); forced words use `|` for alternatives and require
  `num_beams > 1` (enforced by `get_error_message`).

## Performance notes

The captioning performance work was measured, fixed, and re-measured (Nov
2026). All numbers live in `dev_local/perf_captioning_report.md`
(**gitignored** — only present on some machines; read it if it exists), and
the verified test suite is
`/tmp/opencode/taggui-bench/scripts/test_fixes.py` (Parts A–D, 45 checks;
not part of the repo, needs the repo + its venv on `sys.path`).

### Worker side (per image)

- **The model inference is the dominant per-image term** (~45 ms of a ~66 ms
  total for WD Tagger at 1024² on GPU). An earlier draft of the report
  claimed a ~47 ms "Python loop" — that was a measurement artifact:
  `WdTaggerModel.generate_tags` calls `session.run(...)` as its first
  statement, and the stage bench measured `generate_tags`, so inference was
  double-counted (report §0).
- The pure-Python post-processing loop was ~3 ms (WD, 10,861 tags) / ~8.8 ms
  (PixAI, 30,877 tags) per image. After vectorizing to the shared
  `select_top_tags` ("Fix 1", both taggers) it is ~0.3 ms / ~1.5 ms.
- When benchmarking a tagger's "loop", **fake the inference** (monkeypatch
  `InferenceSession.run` / the `model(pixel_values)` call) or you re-measure
  inference.

### GUI side (per caption) — the part that scaled with the dataset

The old per-caption path was `count_tags` (full recount of **all** images) +
`SELECT name FROM tags` over the **whole** database + merge/sort + completer
update. It grew with both dataset and database size (19.9 ms at 20k images;
37.5 ms at 20k images + a 50k-tag database). The current path
("Fixes 2–4"):

- **Fix 2 — incremental tag counter.** `update_image_tags` /
  `update_image_description` set the `_pending_tag_delta` /
  `_pending_description_only` flags before emitting `dataChanged`; the only
  `dataChanged` handler (`MainWindow.on_image_data_changed`) applies
  `TagCounterModel.apply_tag_delta` for single-image changes and falls back to
  a full `count_tags` for batches/undo. Description-only captions do **neither**
  a recount nor a suggestion refresh. The same delta mechanism covers the
  duplicate-copy refresh a save emits (`_pending_sync_deltas`, one pair per
  synced copy) — both the completed-batch-save emission and, since the
  per-caption fix, the single-image save in `update_image_tags`: that
  emission no longer triggers a second full recount or an extra database
  tag-name scan (the scoped-op-with-out-of-scope duplicates case that
  otherwise recounted twice; without this, a caption on an image with
  duplicate copies — the combined change spans several rows — also
  recounted).
- **Fix 3 — cached database tag names.**
  `MainWindow._cached_database_tag_names` is a **`list[str]`** (the
  alphabetical `get_database_tag_names` result) — **a list, not a set**:
  iterating a set of 50k names measured ~3× slower than the equivalent list
  (23.4 ms vs 7.2 ms), and the earlier per-caption
  `cached.update(local_names)` was redundant (the merge starts from the tag
  counter, which holds the local names). The cache must be invalidated
  (`= None`) in `_apply_storage_backend`, `on_database_changed`, and the
  full-recount branch of `on_image_data_changed` — new places that can change
  the stored tag set must do the same.
- **Fix 4 — the All Tags view reset is deferred for the duration of a
  captioning run.** Fixes 2 & 3 removed the *data* cost, but every
  per-caption counter update still ran `beginResetModel`/`endResetModel` on
  `TagCounterModel`, and that reset re-lays out **every** All Tags row: in
  the real GUI at 8,531 images / 3,730 unique tags the reset cycle was 47.6
  ms per caption (`endResetModel` 46.8 ms,
  `all_tags_list.doItemsLayout` 58.4 ms — the data side,
  `Counter.most_common()`, is 0.3 ms). The cost scales with the **tag
  vocabulary**, not the image count, so on larger datasets it is the
  reported "UI completely freezes" during captioning. While a run is in
  flight, `count_tags` / `apply_tag_delta` route the reset through
  `_notify_all_tags_view()`: they update `tag_counter` / `most_common_tags`
  but only set `_view_reset_pending`. `MainWindow.on_is_captioning_changed`
  (wired to `AutoCaptioner.is_captioning_changed`, emitted by
  `set_is_captioning()` at run start and at run end/cancel) sets
  `TagCounterModel.defer_view_reset` for the run's duration and applies one
  consolidated `flush_view_reset()` when the run ends —
  `QSortFilterProxyModel` re-applies its active sort after a source reset
  (verified empirically), so the list comes back correctly sorted. User
  actions must never act on a stale row→tag mapping (a tag whose count
  reached 0 — possible with the tag-removing caption positions — would index
  out of range), so every read of the All Tags pane flushes first via
  `AllTagsEditor.flush_counter_view`: `mousePressEvent`, the Delete-key path
  of `keyPressEvent`, `handle_selection_change` (FILTER_IMAGES),
  `copy_selected_tags_to_clipboard`, `doubleClicked` (before the inline-edit
  delegate reads the row), and `TagCounterModel.setData` (the inline rename
  commit).

Measured per-caption GUI chain (30 tags/image, idle machine): old 1.2–37.5 ms
→ new **~0.2 ms (1k-tag DB) / ~6.8 ms (50k-tag DB)** — that is the data
side, and it is **flat in image count**. The view side (Fix 4) was not in
those numbers: measured in the real GUI at 8,531 images / 3,730 unique tags,
the per-caption All Tags reset alone was 47–58 ms, and after deferral the
full per-caption GUI cost (`update_image_tags_total`) is ~12.4 ms (was
40.5 ms), `apply_tag_delta` 0.65 ms (was 45.4 ms), and `count_tags` (pure
recount, no reset) 13.7 ms (was 56.1 ms) — the GUI side can no longer
outrun the model.

### Bench hygiene on this machine

- The harness's `llama-server` (look up its PID; it holds ~23 GB of the RTX
  3090's VRAM) saturates CPU **and** GPU while it generates — measurements
  taken near it inflate 100–1000×. Bench only when a 1-second `/proc/stat`
  sample shows the whole system at ~0.5% busy; `ps` `%CPU` is a lifetime
  average and cannot be trusted for this.
- Report the **minimum** over iterations: contention only inflates numbers.
- Isolated XDG databases (the bench/test scripts point `XDG_DATA_HOME` at
  `/tmp/opencode/taggui-bench/xdg-data/`) **persist across runs**, and the
  database is keyed by **content hash**: byte-identical test images (e.g.
  solid-color PNGs) collide with prior runs, so "updated" tags silently no-op
  against the stale record. Delete the DB at test start or generate
  `os.urandom` pixels per run.

## Recipe: adding a new captioning model

1. Create `taggui/auto_captioning/models/<name>.py` with a small subclass:
   - For a Hugging Face model: subclass `TransformersCaptioningModel`,
     override `get_default_prompt()` / `format_prompt()` /
     `postprocess_*` as needed (see `phi_3_vision.py` or `llava_next.py`).
   - For a llama.cpp GGUF model: subclass `LlamaCaptioningModel` and implement
     `get_model_repo_id()`, `get_model_file_name()`, `get_vision_file_name()`
     (see `gemma_4.py` and `qwen_3_8.py`). Set `thinking_end_token` if its
     chat template has a thinking block, `supports_reasoning_effort` if it
     takes a `reasoning_effort` variable, and add a branch to
     `llama_settings.get_llama_defaults` with the model's `n_ctx` default and
     layer count (kept in sync with the `models_list` dispatch).
2. Import and register it in `models_list.py`: add the display id to `MODELS`
   and a branch in `get_model_class()` (mind the substring-match ordering).
3. If it needs new settings rows, add a `SettingGroup` in
   `settings_group.py`, register a widget in `CaptionSettingsForm` (with the
   group), read the key in `get_caption_settings()`, and consume it in the
   model's `__init__` + `update_caption_settings`.
4. Test both a fresh model load and switching back and forth between models
   (the subprocess-reuse path sends `update-settings` instead of reloading).

## Gotchas and known issues

- **Run the test suite after changes** (see "Tests"): the in-repo pytest
  suite is the regression net (storage, filtering, tag operations, the
  tag-counter deltas, the Find Duplicates dialog's state machine, the
  captioning thread/subprocess plumbing, the lazy-startup invariant).
  Real-model behavior is still verified by running the GUI — the heavy ML
  libraries are imported lazily (see "Lazy startup" below): the GUI starts
  without loading `torch`/`transformers`/`onnxruntime`/`llama_cpp`, and
  each captioner loads only its own backend when selected. The earlier
  standalone perf suite (`/tmp/opencode/taggui-bench/scripts/test_fixes.py`,
  not in the repo) is superseded by it for regression purposes.
- **The database is keyed by content hash, not path.** Copying an image file
  into the folder (or a byte-identical file in another folder) shares the
  original's record and tags — that is a feature, but it means byte-identical
  test images collide with prior runs (updates silently no-op against the
  stale record), and "delete the file" does not remove the record (neither
  should it; the record may belong to another copy).
- **Find Duplicates** (see the "Find Duplicates dialog" section): in
  database storage mode the *Duplicates-mode* tag actions are intentionally
  disabled (the copies share one tag record, so tagging one copy tags all
  of them — Near Duplicates groups are different content and work in both
  storage modes); the
  `move_images_to_folder` helper must stay never-overwrite (a colliding name
  gets a numeric suffix, and an image is never renamed onto an existing
  caption it would silently adopt); moving or deleting never touches the
  database — do not "fix" a moved file's stale `hash_cache` row, it is
  re-resolved on the next load. The dialog's tag actions rely on
  `add_tags_per_image`'s single combined `dataChanged`; do not add a second
  `dataChanged` consumer for them (see the pending-delta flags gotcha).
- **`_upsert_image` never deletes tag rows.** When an image loses a tag, the
  `image_tags` row goes away but the `tags` name stays — by design, so every
  tag ever stored remains a suggestion. Don't "clean up" the `tags` table.
- **D1 — text-file mode must never create record rows.** `TextFileStorage`
  may only read the `hash_cache` table and buffer/flush `hash_cache` rows
  (derived data); it must never touch `images`/`tags`/`image_tags`.
  `SqliteStorage.load_image` imports caption files *additively only* — an
  existing record is never re-imported — so any record created in text mode
  (even an empty one) would silently block the caption import on a later
  switch to database mode, dropping the `.txt` tags from the database view.
  Guarded by the regression suite (`test_text_mode_cache.py` T2/T3/T9/T10).
- **The pending-delta flags are consumed exactly once.**
  `MainWindow.on_image_data_changed` is the only `dataChanged` handler and
  reads/clears `_pending_tag_delta` / `_pending_description_only` /
  `_pending_sync_deltas`; adding a second handler (or emitting an extra
  `dataChanged` for the same edit) will either re-run the full recount or
  drop the delta. Each flag is set right before its `dataChanged` and
  consumed by that emission's slot. `_pending_tag_delta` and
  `_pending_sync_deltas` **are** set together for the same emission by
  `update_image_tags` (a single-image save that refreshed duplicate
  copies); `_pending_description_only` is never set together with the
  others (it implies both are cleared).
- **`_cached_database_tag_names` must stay a `list`, not a `set`.** At 50k
  tag names, iterating a set measured ~3× slower than the equivalent list
  (see "Performance notes"), and any new code path that can change the stored
  tag set must invalidate the cache (`= None`).
- **Storage is captured at construction time.** `ImageListModel` and both
  backends hold the `tag_separator` from when they were built, and switching
  backends only takes effect after `set_storage` + directory reload
  (`MainWindow._apply_storage_backend`); code that reads settings directly
  instead of the active storage will see stale data after a switch.
- **`self.device` only exists on the transformers backend.**
  `TransformersCaptioningModel.__init__` sets `self.device` (a `torch.device`);
  the llama-cpp backend has no such attribute. Never reference `self.device`
  from `AutoCaptioningModel` or code shared by both backends.
- **`llama-cpp-python`'s CUDA wheels have no RPATH to the nvidia pip
  packages.** `libllama.so` links against `libcudart.so.13` /
  `libcublas.so.13`, which live in `<site-packages>/nvidia/cu13/lib/`
  (they arrive as transitive dependencies of torch via `nvidia-cudnn-cu13`
  — in CUDA 13 the core packages are the *unsuffixed* `nvidia-cuda-runtime`
  and `nvidia-cublas`, versioned 13.x). PyTorch's own libs find them via a
  baked-in RPATH, but `libllama.so` has none, so `import llama_cpp` fails
  with `libcudart.so.13: cannot open shared object file` unless
  `LD_LIBRARY_PATH` is set. `utils/cuda_preload.py`
  (`preload_cuda_libs()`) therefore preloads the cudart/cublas/cublasLt
  libs by absolute path (discovered from the `nvidia` namespace package;
  best-effort, no-op when they're on the loader path already or absent),
  and `llama_captioning_model.py` calls it before the `llama_cpp` import.
  If you move the `llama_cpp` import elsewhere, keep that call (or an
  equivalent env fix) before it. `CUDA_MAJOR` in that module must stay in
  sync with the llama-cpp-python wheel in `requirements.txt` (currently
  `cu132`) — the nvidia pins in `requirements.txt` (marked
  `platform_system == "Linux"`, because `nvidia-cublas` ships **no Windows
  wheel**; the `!= darwin` marker would break Windows installs) are the
  other half of that sync. The load failure surfaces as a `RuntimeError`
  from llama-cpp-python 0.3.x's ctypes loader (not `ImportError`), and
  `models_list._import_llama_model` rewords it into an actionable message
  for the GUI console — keep the catch tuple `(RuntimeError, OSError)` so
  older/newer versions' `OSError`/`ImportError` forms still get reworded.
  The Windows branch of `cuda_preload.py` is **unverified**: it is
  reachable (the `cu132` index ships win_amd64 wheels) and needed
  (llama-cpp-python's own loader only adds `CUDA_PATH/bin`+`lib` for a
  *system* toolkit, not the pip-package `nvidia/cu13/bin`), but it has
  never been exercised on a Windows machine.
- **The Qwen4 model needs a `llama-server` binary from December 2026 or
  newer** (llama.cpp merged Qwen4 support on 2026-12-03; no released
  llama-cpp-python has it — see "Class hierarchy for models"). The
  installer provides one: `install.py` downloads the pinned build
  (`llama_cpp_pin.json`, b13171) into the gitignored `bin/llama.cpp/`
  folder, and the backend resolves it there (order: `llama_server_path`
  setting → managed `bin/` → PATH; `check_server_build` verifies the
  build number — minimum b13171 — before launching, with an actionable
  error otherwise). **The pin file's hashes are null until
  `python tools/update_pin.py b13171` fills them** (the download is
  several hundred MB per asset) — until then the installer refuses the
  unverified binaries unless `--allow-unverified` is passed. The variant
  is auto-detected from the GPU driver (`llama_runtime`: `nvidia-smi`
  driver version, ≥ 580 → cuda13 — an **unverified** heuristic;
  RTX 50-series probably needs CUDA 13; `--variant` overrides it). With
  no binary at all the run fails with the actionable `get_error_message`
  before any load. The server child is torn down with the worker: the
  worker's SIGTERM handler + the model's `cleanup()` cover cancel and
  polite shutdown, and a worker killed without running its cleanup
  (SIGKILL, OOM) is covered on Linux via `PR_SET_PDEATHSIG`
  (`_set_parent_death_signal`, passed as `preexec_fn` — which `Popen`
  rejects with `ValueError` on Windows, so it is never passed there) and
  on Windows via a kill-on-close job object: the worker creates the job
  and assigns the server's handle (`Popen._handle`) to it after `Popen`,
  and the job handle is deliberately never closed, so the worker's death
  closes the last handle and the kernel kills the server. The job path is
  **best effort (every failure only prints a note) and never exercised on
  a real Windows machine** — the Win32 struct's DWORD fields are
  `c_uint`, not `c_ulong`: Win32 DWORD is 4 bytes on Windows *and*
  Linux, `c_ulong` is 8 bytes on Linux (LP64) and would corrupt the
  layout there. macOS has neither protection — a worker killed there can
  orphan the server holding the model's memory. The model download is
  tens of GB (shard 1 + mmproj + the chosen n-gram table — ~41 GB at
  the default BF16, ~22 GB at Q8_0 — into the app's models directory);
  the table is **linked** as the model's second shard, never copied. Live
  verification of the model itself is still pending (the harness
  llama-server holds the GPU — see
  `dev_local/qwen4_captioning_model_plan.md` §6), including the effort
  values against the GGUF's embedded template (the TODO in
  `models/qwen_4.py`).
- **The llama.cpp kwargs are GPU-oriented; CPU testing is constrained.**
  `type_v=8` (quantized V cache) is rejected without `flash_attn`
  ("quantized V cache requires flash_attn to be enabled"); Gemma 4's
  hybrid sliding-window layers fall back to a full-size SWA cache
  (~25-30 GB) whenever FA is off, regardless of `n_ctx` (see `gemma_4.py`).
  In the installed build (llama 0.5.0 / ggml 0.25.3, cu132 wheels) the
  CUDA backend is hard-linked into the ggml base libraries (it cannot be
  removed from the lib dir, and `GGML_CUDA_DEVICES=none` is ignored), so
  even `n_gpu_layers=0` still allocates the compute-graph scratch buffer on
  the GPU — on a busy 3090 that OOMs at context creation. CPU smoke tests
  therefore need: `n_gpu_layers=0`, `flash_attn=False`, `type_k=type_v=0`,
  a small `n_ctx`, and a model small enough that its graph buffers fit in
  the free VRAM (`/tmp/opencode/perf/test_llama_small_cpu.py` uses a ~3B
  multimodal model for exactly this reason).
- **The vision (mmproj) model is pinned to the GPU by default — and a full
  GPU aborts the process.** `MTMDChatHandler.__init__` (llama-cpp-python)
  takes `use_gpu: bool = True`, and its `_init_mtmd_context` sets
  `ctx_params.use_gpu` from it; the app's `LlamaVisionChatHandler` forwards
  `**kwargs` to the base, so it is configurable, but
  `LlamaCaptioningModel.get_chat_handler` never passes it (and
  `get_llama_kwargs` hard-codes `n_gpu_layers=-1`), so the llama backend
  always puts *everything* on the GPU — the UI's CPU/GPU device setting has
  no effect on it. Worse, when the clip buffer allocation fails (GPU out of
  memory), the C code hits `GGML_ASSERT(buffer)` in
  `clip_model_loader::load_tensors` and the process dies with SIGABRT
  (core dump) instead of raising a Python error. For CPU tests pass
  `use_gpu=False` to the chat handler (see `test_llama_small_cpu.py`);
  consider honoring the `device` captioning setting (and degrading to a
  clean error on allocation failure) as a follow-up.
- **Cancel semantics:** canceling sets the QThread's `is_canceled` flag and
  `ModelSubprocessManager.cancel()` terminates the worker process — that is
  what stops an in-flight generation, because a worker blocked inside a model
  will not read the request queue. `CaptioningThread` treats the resulting
  process death as a clean stop (no error alert) when `is_canceled` is set,
  and as an error otherwise; the next run spawns a fresh worker. Trade-off:
  canceling unloads the model from memory. A designed in-process alternative
  that keeps it warm is documented in "Designed but unimplemented: cancel
  that keeps the model warm" in the auto-captioning section.
- `ModelSubprocessManager._config_signature` is transformers-oriented (see the
  TODO in that file); e.g. switching llama model files with the same `model_id`
  would incorrectly reuse the process. It does include the llama.cpp
  *model-load* settings (`llama_settings` `n_ctx`/`n_gpu_layers`/
  `kv_cache_type` — `Llama` constructor arguments) and the Qwen4
  `ngram_table` choice (the linked second shard changes at load time), but
  deliberately not the thinking settings: those are per-request
  (chat-template variables the worker updates in place on the reuse path
  on the in-process backend; body fields on the llama-server one — see
  "llama.cpp model-load and thinking settings").
- Closing the Auto-Captioner dock (`closeEvent`) or quitting the app calls
  `model_manager.shutdown()`, killing the worker process — the model is not
  kept warm across dock close/open.
- `run_gui.py` calls `settings.clear()` on an uncaught startup exception —
  beware when debugging crashes.
- `Moondream1.patch_source_code()` **rewrites a file in the Hugging Face
  cache** (`modeling_phi.py`) and reloads — a side effect to know about.
- `dev_local/todo.txt` (if present) tracks open items at the time of writing:
  model configs not fully shared between model types (UI can show wrong rows),
  "Start caption with" appearing at start *and* end of captions, and a fixed
  WD-tagger "show probabilities" reload bug.
- `QImageReader.setAllocationLimit(0)` is set in `run_gui.py` to allow huge
  images; keep it.
- Exif orientation is handled in multiple places (dimension swap in
  `DirectoryLoadTask`, `exif_transpose` in `TransformersCaptioningModel.load_image`,
  `setAutoTransform` in thumbnails/full-image loads). If you add an image
  read path, handle it there too.
- PyInstaller: `taggui.spec` bundles `clip-vit-base-patch32/` and the icon, and
  `run_gui.py` contains a `compile_worker` argv re-exec hack for PyTorch in
  bundles. `get_resource_path` must be used for bundled resources.
- **PySide6 returns non-owning wrappers for reference-typed values.**
  `option.font` (from a `QStyleOptionViewItem` built transiently by Qt in
  `sizeHint`/`paint`) wraps the option's internal C++ `QFont`, which is
  destroyed with the option: keeping the returned wrapper (e.g. as a dict
  key in a long-lived cache) dangles, and the *next* hash/lookup of that key
  raises `RuntimeError: Internal C++ object (QFont) already deleted`.
  `ImageListItemDelegate._text_heights` therefore copies the font
  (`QFont(font)`) before using it as a key. If you cache any other
  reference-typed value returned from a transient C++ object, copy it the
  same way.

## Conventions

- 4-space indent, single quotes, type hints on function signatures,
  `Signal`/`Slot` and `@Slot` decorators for Qt callbacks.
- Qt models are updated with `beginResetModel`/`endResetModel` or
  `dataChanged`; batch operations emit one `dataChanged` spanning min→max row.
- Background work uses `QThreadPool` + `QRunnable` tasks that:
  `setAutoDelete(False)`, register themselves in a strong-reference `set`
  (registry) they remove from in `finally`, and use a generation counter so
  superseded results are discarded. Keep this pattern — it fixes Qt
  worker-thread GC/crash issues documented in the code comments.
- Worker-thread signals are delivered to the GUI thread via queued
  connections; slots must not assume they run where the signal was emitted.
- User-facing strings use plain English; confirmation dialogs use
  `get_confirmation_dialog_reply`.
- There is no linter/formatter config in the repo; match the surrounding
  style rather than reformatting.
