# TagGUI

<img src='images/icon.png' alt='TagGUI icon' width='128'>

Cross-platform desktop application for quickly adding and editing image tags
and captions, aimed towards creators of image datasets for generative AI
models.

<img src='images/screenshot-v1.25.0.png' alt='TagGUI screenshot' width='100%'>

## Features

- Keyboard-friendly interface for fast tagging
- Tag autocomplete based on your own most-used tags (all the tags in the
  database, no matter which folder is open)
- Integrated token counter (for Stable Diffusion)
- Automatic caption and tag generation
- Description box for free-form, natural language image descriptions
- Tags and descriptions stored in a local SQLite database by default (or in
  classic `.txt` caption files), so tags follow each image across folders
- Duplicate file handling: byte-identical copies are detected in both
  storage modes, with an `n/k` indicator, a `Duplicates` filter, a
  `Find Duplicates...` review dialog (for exact and near duplicates),
  and cleanup actions
- Background-generated thumbnails with an on-disk cache, so re-opening a
  folder is fast
- Caption models that run on llama.cpp through a prebuilt `llama-server`
  binary, including Gemma 4 31B, Qwen 3.8 27B, and Qwen4 35B
- Batch tag operations for renaming, deleting, and sorting tags
- Tagging near-identical (variant) images together, with a synchronized grid preview
- Advanced image list filtering
- Image list sorting by path, name, file size, resolution, tag count,
  token count, and more, in ascending or descending order
- Loading large folders in the background with a progress bar, so the image
  list fills in while you wait
- An optional `WxH` resolution badge on each thumbnail in the image list

## Installation

This fork does not yet publish prebuilt releases, so you install it by running it
from source.

### 1. Install Python

Install **Python 3.12** (recommended; 3.11 also works) from
[python.org](https://www.python.org/downloads/).
On Windows, tick the box that says **"Add Python to PATH"** before clicking
Install.

### 2. Get the code

Download this repository (the green **Code** button on the GitHub page, then
**Download ZIP**) and extract it somewhere you want to keep the app, or
`git clone` it if you prefer.

### 3. Run the installer

From the app folder, run the one-shot installer — it creates the virtual
environment, installs the dependencies, and downloads the llama.cpp
runtime the llama.cpp caption models need:

**On Windows:**

```
install.bat
```

**On macOS / Linux:**

```
./install.sh
```

(Or run `python install.py` / `python3 install.py` directly — the launchers
are thin wrappers around it.)

The installer runs with your system Python (it needs no libraries of its
own) and:

1. Creates a virtual environment in `venv/`.
2. Installs the dependencies from `requirements.txt` into it — several
   gigabytes the first time, because they include the runtimes for
   automatic captioning (PyTorch, Hugging Face transformers, and
   ONNX Runtime).
3. Downloads a pinned llama.cpp build into the `bin/` folder — the
   `llama-server` binary the llama.cpp caption models run. On Linux and
   Windows the GPU variant is detected automatically from your NVIDIA
   driver; pass `--variant cuda12|cuda13|vulkan|cpu` to pick one. On
   macOS there is no variant choice — the single (Metal) build is
   installed automatically. Pass `--skip-llama` to skip this step (only
   the llama.cpp caption models need it).

It is safe to re-run: an existing `venv/` is reused, and already-installed
binaries are left alone.

> The llama.cpp downloads are checked against SHA-256 hashes recorded in
> `llama_cpp_pin.json` (filled in for the pinned build). The installer
> refuses downloads that fail verification — pass `--allow-unverified` to
> install anyway, or re-run `python tools/update_pin.py <build>` after a
> build bump to re-pin them.

> If the Auto-Captioner cannot start a llama.cpp model and its console says
> the `llama-server` binary could not run (for example, a downloaded GPU
> build that does not match your driver), re-run the installer with a
> different `--variant` (or `--variant cpu`) — delete the `bin/llama.cpp/`
> folder first, because already-installed binaries are left alone.

### 4. Install manually instead (optional)

If you prefer to skip the installer: a virtual environment is a private
folder that holds this app's Python libraries so they don't interfere with
anything else on your computer.
Open a terminal, go into the app folder, and run:

**On Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> If the activate command fails with a message about scripts being disabled,
> run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, answer `Y`,
> then try the activate command again.

**On macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The first install downloads several gigabytes, because it includes the
runtimes for automatic captioning (PyTorch, Hugging Face transformers,
and ONNX Runtime).

The llama.cpp caption models (Gemma 4, Qwen 3.8, Qwen4) additionally need a
`llama-server` binary from December 2026 or newer: put one on your PATH, or
set its path in `File` -> `Settings` — the installer's step 3 is the easy
way to get one.

### 5. Run the app

From the app folder, run the app with the virtual environment's Python
(the installer created `venv/`; if you installed manually, activate the
environment first):

**On Windows:**

```
venv\Scripts\python.exe taggui/run_gui.py
```

**On macOS / Linux:**

```
venv/bin/python taggui/run_gui.py
```

(or activate the `venv` first — then plain `python taggui/run_gui.py`
works.)

(Run it this way, not as `python -m taggui.run_gui`.)

- Linux users: You may need to install `libxcb-cursor0`.
  (See [this Stack Overflow answer](https://stackoverflow.com/a/75941575).)

## Testing

The repository includes a test suite (`tests/`) that runs headless, no
display, GPU, or network needed.
From the app folder, with the virtual environment activated:

```bash
pip install -r requirements-dev.txt  # once: the test dependencies
python -m pytest                     # the full suite (the default)
```

The suite reports code coverage on every run and fails if it drops
below the configured floor.
To generate a browsable HTML coverage report:

```bash
python -m pytest --cov-report=html:coverage_html
```

then open `coverage_html/index.html` in a browser.

## Usage

Load the directory containing your images by clicking the `Load Directory`
button in the center of the window (or `File` -> `Load Directory`).
By default, tags and descriptions are loaded from, and saved to, a local
SQLite database (see [Tag and description storage](#tag-and-description-storage)).
You can also store them in `.txt` files next to the images instead.

When you load (or reload) a folder, its images load in the background in
chunks rather than all at once. While a load is in flight, a progress bar
appears under the `Selection mode` row in the `Images` pane: indeterminate
while the file list is being scanned, then a running count of the images
loaded, for example `1,200 / 5,000 images loaded (24%)`. The list fills in
row by row as each chunk finishes, so you can start browsing and tagging as
soon as the first images arrive.

### Image Description

Each image also has an `Image Description` box in the `Image Tags` pane,
below the tag list.
It is intended for free-form, natural language descriptions that do not need
to be divided into tags.
Descriptions are saved automatically together with the tags: in the database
by default, or, in text-file storage mode, in the same `.txt` file as the tags
(the tags first, then a blank line, then the description).
You can also direct generated captions into the description by choosing one
of the description options in the `Caption position` setting in the
Auto-Captioner pane (for example, `Overwrite the description`).

## Image caching

When you load a directory, TagGUI generates the thumbnails for the image list
in the background, so you can start tagging right away.
Each thumbnail it generates is also saved to an on-disk **thumbnail cache**,
so the next time you open the folder TagGUI reads the cached thumbnails
instead of decoding the — often much larger — original images again.
This is what makes re-opening a large folder fast: the first time you open
it, the cache fills in quietly in the background, and every open after that
is fast.

A few details worth knowing:

- The cache is keyed by the **content** of the image (the same hash that
  identifies it for [tag storage](#tag-and-description-storage)).
  That means identical images in different folders share one cached
  thumbnail (see [Duplicate files](#duplicate-files)), and a cached
  thumbnail can never be stale: as soon as an image file's bytes change, its
  thumbnail is generated again.
- The cache is a disposable optimization.
  Every entry can always be regenerated from the original image, so clearing
  the cache is always safe.
- The cache works in **both storage modes**. In text-file mode the database
  is used only for the content hashes that key the cache (never for the tags
  or description, which stay in the caption files) — so the database
  location matters in text-file mode, too.

The cache is stored in your platform's cache directory:

- Windows: `%LOCALAPPDATA%\taggui-describe\thumbnails`
- macOS: `~/Library/Caches/taggui-describe/thumbnails`
- Linux: `~/.cache/taggui-describe/thumbnails`

You can adjust its size and clear it in `File` -> `Settings`:

- **`Thumbnail cache max size (MB)`** — the maximum size of the cache
  (default `4096` MB, i.e. 4 GiB, which holds the 200-px thumbnails of tens
  of thousands of images).
  Once the cache grows past the limit, the least recently used thumbnails are
  removed at the next startup.
- **`Clear Thumbnail Cache...`** — deletes all cached thumbnails right away.
  They are regenerated as needed the next time their images are shown.

## Tagging variant images

<img src='images/screenshot-variant-tagging.png' alt='Variant tagger workflow' width='100%'>

Many datasets contain **sets of near-identical images** — the same base picture
with small differences (a changed expression, color, or accessory).
TagGUI has a dedicated workflow for tagging these together instead of one at a time.

When you **select two or more images** (with the feature enabled in
**`Settings`**, which it is by default), the `Image Tags` pane and the center
preview switch to a multi-image mode:

- **Synchronized grid preview** — the center preview shows every selected image
  in a single grid that shares one zoom and pan, so you can line up the same
  detail across all of them at once. The **current** image has a **highlight
  outline**; use `Left` / `Right` (or `Up` / `Down` at the top/bottom of the
  tag list) to move the current image through the selection without changing
  selected images. Clicking a cell also makes that image current.
  - If the selection is bigger than **`Max grid cells for multi-image
    preview`** (default `12`), the grid is split into pages of that many cells,
    and cycling the current image walks through the current page before moving
    on to the next. A small overlay in the corner of the preview shows the
    total number of images, and the current page when there is more than one
    (for example, `Page 2/3 · 25 images`); you can hide it and adjust its text
    size and background transparency in `Settings`.
- **Grouped `Image Tags` pane** — the pane shows a single combined tag list,
  but each tag now carries a **`k/N` badge** for how many of the `N` selected
  images have it:
  - **`Common`** tags are on **every** selected image (the badge reads `N/N`).
  - **`Differences`** tags are on **some but not all** of them (`k/N`, with `k`
    below `N`). Selecting a Differences tag **dims the grid images that don't
    have it**, so the ones that do stand out. Hover an image to brighten it
    briefly, or — for keyboard use — **hold `Ctrl`** to brighten the current
    image while you decide whether to add the tag to it.

A **scope toggle** at the top of the pane controls where the `Add Tag` box
adds tags:

- **`All images`** (default) — tags go to **all selected images**.
- **`Current image only`** (the button highlights) — tags go to just the
  **current** (outlined) image, so you can adjust one variant without touching
  the rest.

You can also **right-click a tag** in the grouped list to copy it, or *Add to*
/ *Remove from* **all selected** images or **the current image**, applying a
tag to either scope without changing the toggle (each action is only offered
when it would do something). Pressing `Delete` removes the selected tags from
all selected images. The normal list behaviors apply too: double-click (or
`F2`) to rename, and select several tags with `Ctrl`/`Shift`+click to apply
them at once.

The grouped list behaves like the normal tag list: tags keep a **stable
position** as you edit, so removing a tag from one image only updates its
`k/N` count instead of reshuffling the list. Newly added tags go to the end,
renamed tags keep their position (if the rename merges into a tag that was on
only some of the images, that tag moves to the place of the tag you renamed),
and undo/redo puts tags back exactly where they were.

At the bottom of the pane, the **`X common · Y differences` counts** double as
**filters**: click `common` to show only the tags on every selected image,
click `differences` to show only the ones that differ, and click the active
one again to show everything. Choosing `differences` also switches the scope
toggle to **`Current image only`**, and `common` switches it back to
**`All images`**, so the `Add Tag` scope matches what you're looking at.

> [!NOTE]
> - In multi-image mode the `Image Description` box and the token counter are
>   hidden, since they apply to a single image.
> - You can turn this off (and always keep the single-image view) with
>   **`Settings` → `Group tags & show grid when multiple images are selected`**
>   (on by default).
> - **`Max grid cells for multi-image preview`** caps how many images are
>   drawn in the grid at once (default `12`, range `4`–`64`), so large
>   selections are split into pages.
> - **`Show grid page/count overlay`** (together with the overlay's text size
>   and background transparency) controls the small page/count label in the
>   grid preview.

## Automatic Captioning

<img src='images/auto-captioner-v1.18.0.png' alt='Auto-captioner screenshot' width='100%'>

In addition to manual tagging, you can automatically generate captions or tags
for your images inside TagGUI.
GPU generation requires a compatible NVIDIA GPU, and CPU generation is also
supported.

To use the feature, select the images you want to caption in the image list,
then select the captioning model you want to use in the Auto-Captioner pane.
If you have a local directory containing previously downloaded models, you can
set it in `File` -> `Settings` to include the models in the model list.
Click the `Start Auto-Captioning` button to start captioning.
You can select multiple images to batch generate captions for all of them.
It can take up to several minutes to download and load a model when you first
use it, but subsequent generations will be much faster.

In addition to the Hugging Face models, TagGUI supports caption models that
run on [llama.cpp](https://github.com/ggml-org/llama.cpp) through a
prebuilt `llama-server` binary.
These models are downloaded automatically from Hugging Face as GGUF files on first use,
or loaded from a local model directory (set in `File` -> `Settings`) that
contains the model file and its vision projector file. Models auto-downloaded
by an older version of the app are not reused — they download again into the
app's models directory on first use.

TagGUI also supports the **Qwen4-35B-A3B** vision captioning model. The
`llama-server` binary is the backend for every llama.cpp model (no released
llama-cpp-python supports Qwen4). The installer (step 3 above) downloads a
pinned llama.cpp build into `bin/` and the app finds it automatically; you
can also point `File` -> `Settings` -> `llama-server binary path` at your
own build from December 2026 or newer.
Its model files download automatically on first use, including its large
**n-gram table** — pick its size in the model's settings (`N-gram table`:
`BF16`, ~41 GB, the default, the model card's recommendation, or `Q8_0`,
~22 GB, the smaller download). The table is read from disk while
captioning, so keep the models directory on an SSD.

TagGUI also supports tagger models, which generate a list of tags (rather than
a free-form caption) for each image: the [WD Tagger family](https://huggingface.co/SmilingWolf) and the
[PixAI Tagger](https://huggingface.co/pixai-labs/pixai-tagger-v1.0).
Tagger output is stored as tags using the same tag separator as manual tags.

### Unloading the model

Captioning models are large, and while a model is loaded it occupies RAM or
VRAM that you might want back for something else.
The small **up-arrow button** next to the `Start Auto-Captioning` button
ejects the model from memory, freeing its RAM/VRAM, without closing the
Auto-Captioner pane.
The button is only enabled while a model is loaded and no captioning run is in
progress, and the console reports `Model unloaded from memory.` once the
unload is done.
The next time you start captioning, the model has to be loaded again, so that
run starts with the model-load delay.
Closing the Auto-Captioner pane or quitting TagGUI unloads the model as well.

### Captioning parameters

`Prompt`: Instructions given to the captioning model.
Prompt formats are handled automatically based on the selected model.
You can use the following template variables to dynamically insert information
about each image into the prompt:

- `{tags}`: The tags of the image, separated by commas.
- `{name}`: The file name of the image without the extension.
- `{directory}` or `{folder}`: The name of the directory containing the image.

An example prompt using a template variable could be
`Describe the image using the following tags as context: {tags}`.
With this prompt, `{tags}` would be replaced with the existing tags of each
image before the prompt is sent to the model.

`Start caption with`: Generated captions will start with this text.

`Remove tag separators in caption`: If checked, tag separators (commas by
default) will be removed from the generated captions.

`Discourage from caption`: Words or phrases that should not be present in the
generated captions.
You can separate multiple words or phrases with commas (`,`).
For example, you can put `appears,seems,possibly` to prevent the model from
using an uncertain tone in the captions.
The words may still be generated due to limitations related to tokenization.

`Include in caption`: Words or phrases that should be present somewhere in the
generated captions.
You can separate multiple words or phrases with commas (`,`).
You can also allow the captioning model to choose from a group of words or
phrases by separating them with `|`.
For example, if you put `cat,orange|white|black`, the model will attempt to
generate captions that contain the word `cat` and either `orange`, `white`,
or `black`.
It is not guaranteed that all of your specifications will be met.

Tagger models (the WD Tagger family and the PixAI Tagger) have their own set
of options:

`Show probabilities`: If checked, the console output shows each tag's
probability.

`Maximum tags`: The maximum number of tags to generate for an image.

`Tags to exclude`: Tags that should not be generated, separated by commas.

WD Tagger models use a single `Minimum probability` threshold: a tag is only
included if its probability is at least that value.

The PixAI Tagger uses per-category thresholds instead, available in the
advanced settings: `PixAI general threshold`, `PixAI character threshold`,
`PixAI style threshold`, `PixAI copyright threshold`, `PixAI meta threshold`,
and `PixAI rating threshold`.
A tag is only included if its probability is greater than the threshold for
its category.
The defaults are the recommended settings from the model card.

Many of the other generation parameters are described in the
[Hugging Face documentation](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation#transformers.GenerationConfig).

#### **Llama.cpp model settings**

llama.cpp models (such as Gemma 4 31B, Qwen3.8 27B and Qwen4 35B) have
their own set of settings, on top of the common rows above.
<details>
<summary>
llama.cpp model settings
</summary>

| Setting | What it does |
| --- | --- |
| `Enable thinking` | Lets the model think before writing the caption, which can improve the quality but is slower and uses more of the context. The model's reasoning is shown in the Auto-Captioner console and stripped from the saved caption automatically. (Qwen 4 has no separate switch — its `Reasoning effort` includes `off`, which turns thinking off.) |
| `Reasoning effort` (Qwen models only) | How much the model thinks before writing the caption. Qwen 3.8: `xhigh` (the default), `medium`, or `low` — only while `Enable thinking` is on. Qwen 4: `xhigh`, `high` (the default), `low`, or `off` (no thinking block) — for this model the row is the only thinking control. |
| `N-gram table` (Qwen 4 only) | The size of the model's n-gram embedding table, downloaded next to the model as its second file: `BF16` (~41 GB, the default, the model card's recommendation) or `Q8_0` (~22 GB, the smaller download). The table is read from disk while captioning, so keep the models directory on a fast drive. Changing the choice re-links the table the next time the model loads. |
| `Seed` (advanced) | The seed for the random number generator: use `-1` for a random seed, or a fixed number to get the same caption for the same image and settings. |
| `Maximum tokens` (advanced) | The maximum number of tokens the model may generate for a caption. |
| `Temperature` (advanced) | How much the model varies its word choices: lower values are more deterministic, higher values more creative. |
| `Top-k` (advanced) | Limits each step to the `k` most likely next tokens: lower values are safer, higher values allow rarer words. |
| `Top-p` (advanced) | Limits each step to the set of most likely next tokens whose probabilities add up to `p` (for example, `0.95` allows the most likely 95% of the choices). |
| `Repetition penalty` (advanced) | Discourages the model from reusing tokens it has already generated, to reduce repetition in the caption. |
| `Context size` (advanced) | The model's context size in tokens (prompt + caption). Larger contexts use more memory for the key/value cache. The selected model's default is applied until you change it. |
| `GPU layers` (advanced) | How many of the model's layers are moved to the GPU — a slider from `0` (the model stays on the CPU) up to the model's layer count, with `All` (every layer on the GPU, the default) at the top end. More layers on the GPU make generation faster. |
| `KV cache type` (advanced) | The quantization of the model's key/value cache: `F16` uses the most memory, `Q4_0` the least, and `Q8_0` (the default) is the recommended balance of quality and memory. |

</details>

## Advanced Image List Filtering

The basic functionality of filtering for images that contain a certain tag is
available by clicking on the tag in the `All Tags` pane.
In addition to this, you can construct more complex filters in
the `Filter Images` box at the top of the `Images` pane.

<details>
<summary>
Click here to see the full documentation for the filter syntax.
</summary>

### Filter criteria

These are the prefixes you can use to specify the filter criteria you want to
apply:

- `tag:`: Images that have the filter term as a tag
    - `tag:cat` will match images with the tag `cat`.
- `caption`: Images that contain the filter term in the caption
    - The caption is the list of tags as a single string, the tags joined by
      the tag separator.
    - `caption:cat` will match images that have `cat` anywhere in the
      caption. For example, images with the tag `orange cat` or the
      tag `catastrophe`.
- `desc`: Images that contain the filter term in the description
    - The description is the free-form, natural language image description in
      the `Image Description` box.
    - `desc:cat` will match images whose description contains `cat` anywhere.
      For example, an image with the description "A cat sitting on a table".
- `name`: Images that contain the filter term in the file name
    - `name:cat` will match images such as `cat-1.jpg` or `large_cat.png`.
- `path`: Images that contain the filter term in the full file path
    - `path:cat` will match images such as `C:\Users\cats\dog.jpg` or
      `/home/dogs/cat.jpg`.
- You can also use a filter term with no prefix to filter for images that
  contain the term in either the caption or the file path.
    - `cat` will match images containing `cat` in the caption or file path.

The following are prefixes for numeric filters. The operators `=` (`==` also
works), `!=`, `<`, `>`, `<=`, and `>=` are used to specify the type of
comparison.

- `tags`: Images that have the specified number of tags
    - `tags:=13` will match images that have exactly 13 tags.
    - `tags:!=7` will match images that do not have exactly 7 tags (images with
      less than 7 tags or more than 7 tags).
- `chars`: Images that have the specified number of characters in the caption
    - `chars:<100` will match images that have less than 100 characters in the
      caption.
    - `chars:>=30` will match images that have 30 or more characters in the
      caption.
- `tokens`: Images that have the specified number of tokens in the caption
    - `tokens:>75` will match images that have more than 75 tokens in the
      caption.
    - `tokens:<=50` will match images that have 50 or fewer tokens in the
      caption.

### Spaces and quotes

If the filter term contains spaces, you must enclose it in quotes (either
single or double quotes).
For example, to find images with the tag `orange cat`, you must
use `tag:"orange cat"` or `tag:'orange cat'`.
If you have both spaces and quotes in the filter term, you can escape the
quotes with backslashes.
For example, you can use `tag:"orange \"cat\""` for the tag `orange "cat"`.
An alternative is to use different types of quotes for the outer and inner
quotes, like so: `tag:'orange "cat"'`.

### Wildcards

You can use the `*` character as a wildcard to match any number of any
characters, and the `?` character to match any single character.
For example, `tag:*cat` will match images with tags like `orange cat`,
`large cat`, and `cat`.

### Combining filters

Logical operators can be used to combine multiple filters:

- `NOT`: Images that do not match the filter
    - `NOT tag:cat` will match images that do not have the tag `cat`.
- `AND`: Images that match both filters before and after the operator
    - `tag:cat AND tag:orange` will match images that have both the tag `cat`
      and the tag `orange`.
- `OR`: Images that match either filter before or after the operator
    - `tag:cat OR tag:dog` will match images that have either the tag `cat` or
      the tag `dog`, or both.

The lowercase versions of these operators will also work: `not`, `and`,
and `or`.

The operator precedence is `NOT` > `AND` > `OR`, so by default, `NOT` will be
evaluated first, then `AND`, then `OR`.
You can use parentheses to change this order.
For example, in `tag:cat AND (tag:orange OR tag:white)`, the `OR` will be
evaluated first, matching images that have the tag `cat` and either the
tag `orange` or the tag `white`.
You can nest parentheses and operators to create arbitrarily complex filters.
</details>

## Image list sorting

The `Images` pane has a **`Sort by`** row, below the `Selection mode` row,
that reorders the image list. The combo box offers these fields:

- `Path` (the default) — the file's full path
- `Name` — the file name
- `Modified` — the file's last modification date
- `Created` — the file's creation date
- `File size` — the size of the image file on disk
- `Resolution` — the image's pixel dimensions
- `Tag count` — the number of tags on the image
- `Token count` — the Stable Diffusion token count of the caption (the same
  count the token counter in the `Image Tags` pane shows)
- `Description` — the length of the image's description

The button to the right of the combo box toggles the sort direction:
`↑` (ascending, the default) or `↓` (descending).
Your field and direction choices are remembered, so the next folder you
load is sorted the same way as soon as its images are in.

Changing the sort re-sorts the loaded images immediately, and your current
image and selection are put back where the new order puts them (images the
filter is hiding are skipped). A `Token count` sort on a large folder can
take a moment: the token counts of images that don't have one yet are
computed in the background, and the list is sorted as soon as they are done.

## Resolution badge

Each thumbnail in the `Images` pane can show a small **`WxH`** label — the
image's pixel dimensions, for example `1024x576` — in its bottom-left corner
on a rounded, semi-transparent dark background, so you can spot
low-resolution images at a glance. The badge is shown by default and is
skipped for images whose size is not known yet or that have no thumbnail.

The badge's appearance is adjusted in `File` -> `Settings`, and the changes
are applied immediately (no restart is needed):

- **`Show resolution badge`** (on by default) — turns the badge on or off.
- **`Resolution badge text size (pt)`** — the size of the badge text
  (default `10`).
- **`Resolution badge background transparency (%)`** — how see-through the
  badge's background is (default `55`; `0` is fully solid, `100` is
  invisible).

## Controls

- ⭐ Previous / next image: `Ctrl`+`Up` / `Down` (just `Up` / `Down` also works
  in some cases)
  - With two or more images selected, this selects a single image just before
    (respectively just after) the selection — the deliberate way to leave a
    multi-image selection. Plain arrows keep the current image inside the
    selection instead.
- Jump to the first untagged image: `Ctrl`+`J`
- Focus the `Filter Images` box: `Alt`+`F`
- Focus the `Add Tag` box: `Alt`+`A`
- Focus the `Image Tags` list: `Alt`+`I`
- Focus the `Search Tags` box: `Alt`+`S`
- Focus the `Start Auto-Captioning` button: `Alt`+`C`

### Images pane

- First / last image: `Home` / `End`
- Select multiple images: Hold `Ctrl` or `Shift` and click the images
- Select all images: `Ctrl`+`A`
- Invert selection: `Ctrl`+`I`
- Right-clicking on an image will bring up the context menu, which includes
  actions such as copying and pasting tags and moving or copying selected
  images to another directory.

### Image Tags pane

- Add a tag: Type the tag into the `Add Tag` box and press `Enter`
- ⭐ Add the first tag suggested by autocomplete: `Ctrl`+`Enter`
- Add a tag to multiple images: Select the images in the image list and add
  the tag
- Delete a tag: Select the tag and press `Delete`
- Rename a tag: Double-click the tag, or select the tag and press `F2`
- Reorder tags: Drag and drop the tags
- Select multiple tags: Hold `Ctrl` or `Shift` and click the tags

### Multi-image (variant) view

With two or more images selected, the panes switch to the multi-image mode
described in [Tagging variant images](#tagging-variant-images):

- Cycle the current image within the selection: `Left` / `Right` (or
  `Up` / `Down` at the top/bottom of the tag list)
- Leave the selection: `Ctrl`+`Up` / `Down` selects a single image just
  before/after it
- Brighten the current image in a dimmed grid: Hold `Ctrl`
- Make a grid cell the current image: Click the cell
- Add or remove the selected tag(s) on one image: Right-click a grid cell

### All Tags pane

- Show all images containing a tag: Select the tag (When `Tag click action` is
  set to `Filter images for tag`)
- Add a tag to selected images: Click the tag (When `Tag click action` is set
  to `Add tag to selected images`)
- Delete all instances of a tag: Select the tag and press `Delete`
- Rename all instances of a tag: Double-click the tag, or select the tag and
  press `F2`

The `Edit` menu contains additional features for batch tag operations:
`Find and Replace` (`Ctrl`+`R`), `Batch Reorder Tags` (`Ctrl`+`B`),
`Remove Duplicate Tags` (`Ctrl`+`D`), and `Remove Empty Tags` (`Ctrl`+`E`).
All of these can be undone and redone (`Ctrl`+`Z` / `Ctrl`+`Y`).
The `File` menu contains `Load Directory` (`Ctrl`+`L`), `Reload Directory`
(`F5` or `Ctrl`+`Shift`+`L`), `Settings` (`Ctrl`+`Alt`+`S`), and `Exit`
(`Ctrl`+`W`).
The `Tools` menu contains `Export Images...` (see
[Export Images](#export-images)) and `Find Duplicates...` (see
[Find Duplicates](#find-duplicates)).

## Tag and description storage

By default, TagGUI stores each image's tags and description in a local SQLite
database file, rather than in a `.txt` file next to the image.
Images are identified by the **content** of the file (a hash of its bytes),
not by its name or location.
That means an image retrieves the same tags and description no matter which
folder you open it from, and renaming, moving, or copying the file does not
lose its tags.

The Add Tag box's autocomplete is drawn from the entire database as well, so
every tag you have ever used is offered as a suggestion, no matter which
folder is open. The count shown next to each suggestion is how many images in
the currently loaded folder use that tag, so the tags you are using most in
this folder sort first and tags that exist only in the database sort last
with a count of zero.
(In text-file storage mode, suggestions are limited to the tags in the
currently loaded folder.)

Existing `.txt` caption files are not ignored: when an image has no record in
the database yet and a caption file sits next to it, its tags and description
are imported into the database automatically.
Importing is additive only — it never overwrites an existing record.

The storage mode and the database location can be changed in
`File` -> `Settings`:

- **`Tags and descriptions storage`** — `SQLite database` (the default) or
  `Text files next to images` (the classic behavior: one `.txt` file per
  image, with the tags first, then a blank line, then the description).
  Switching backends moves no data by default. The confirmation dialog offers
  a *Migrate and override* option, which imports the tags and descriptions of
  the currently loaded images into the database — or writes them to caption
  files, when switching to text files — overwriting the existing data for
  those images.
  Note that even in text-file mode the same database is still used: to cache
  the content hashes of your images, which key the thumbnail cache and drive
  [duplicate detection](#duplicate-files).
  Your tags and description never touch it in that mode.
- **`Database location`** — by default, the database is created at:
  - Linux: `~/.local/share/taggui-describe/taggui-describe.sqlite3`
  - Windows: `%LOCALAPPDATA%\TagGUI-Describe\taggui-describe.sqlite3`
  - macOS: `~/Library/Application Support/TagGUI-Describe/taggui-describe.sqlite3`

  Choose a different location with `Select...` (or restore the default with
  `Default`).
  If a database already exists at the old location, it is moved to the new
  location; if one already exists at the new location, you choose whether to
  overwrite it with the old database or to keep the existing one.
- **`Clear Database...`** — permanently deletes all tags and descriptions
  stored in the database. The database file itself stays in place and remains
  usable, and your image files (and, in text-file storage mode, your `.txt`
  caption files) are not affected.
  Deleting the database file directly has the same effect on the stored data.

## Export Images

Use **`Tools` -> `Export Images...`** to copy the images you are working on
into an output folder.
This is useful for sharing a dataset with someone who does not use TagGUI.

- **Scope** — which images to export: `All images`, `Filtered images`, or
  `Selected images`.
- **Image files** — how the image files themselves are placed in the output
  folder: `Copy` (the default), `Symlink`, or `Hard link`.
- **Move images** — unchecked by default. When checked, each original is
  removed from its current folder to the Recycle Bin after the export, so it
  can be recovered. A confirmation warning is shown before the originals are
  deleted.
  - The original is only removed if the export succeeded; a failed export
    keeps it.
  - An image exported into its own folder is never removed — it is the only
    copy. The same is true when the output folder is that folder reached
    through a symlinked directory.
  - `Copy`: the output folder gets a copy of the data, and the original is
    removed.
  - `Symlink`: a regular file is exported as a real copy, since a link would
    dangle once the original is gone. A source that is itself a symlink is
    still exported as a link — only the link is removed, its target is
    untouched.
  - `Hard link`: the output folder gets a hard link of the data. A source
    that is a symlink is linked through its target, so only the link is
    removed; a broken symlink fails the export and keeps its original.
- **Output folder** — where to export to (choose one with `Browse...`).
- **Write tags to text files** — checked by default: each exported image gets
  its tags and description written to a `.txt` file next to it.
  Uncheck it to export the image files only.

If two images would land on the same file name, the later ones are renamed
(`cat.jpg`, `cat_1.jpg`, ...) so that nothing is overwritten.
Images with no tags and no description do not get a caption file.

## Duplicate files

TagGUI detects duplicates in **both storage modes**: among the loaded images,
two or more files with **byte-for-byte identical content** are duplicates of
each other.
(This is separate from [variant images](#tagging-variant-images), which are
*near*-identical files that keep their own tags.)

What duplicates do depends on the storage mode:

- In **database storage mode** the copies share one tag record (tags are tied
  to the **content** of the file — see [Tag and description
  storage](#tag-and-description-storage)), so they always show the same tags
  and description, and editing one copy updates the other copies
  automatically.
- In **text-file storage mode** each copy keeps its own caption file, so the
  copies do not follow each other automatically.
  To apply a tag change to all copies, use `Select Duplicates` and then any
  batch operation on the selection.

TagGUI makes duplicates easy to spot and clean up:

- **`n/k` indicator** — each duplicate image shows an amber `n/k` marker to
  the right of its file name, where `n` is the position of that copy among
  the duplicates and `k` is the total number of duplicate files (for example,
  `2/3`). Hovering an image shows the same information, for example
  "Duplicate: 2 of 3 files have identical content".
- **`Duplicates` button** — an icon of two overlapping images, in the
  `Images` pane, on the `Selection mode` row. Click it to show only images
  that have at least one other loaded file with identical content, and click
  it again to show everything.
- **`Select Duplicates`** — right-click a duplicate image to select every
  visible copy of it at once.
- **`Delete Duplicates...`** — right-click one copy of a set of
  duplicates to keep it: every other loaded copy of the same file — along
  with any `.txt` caption files next to them — is moved to the trash. No
  selection is needed, and copies hidden by a filter are deleted too. A
  confirmation dialog lists exactly which files are kept and which are
  deleted.

## Find Duplicates

Use **`Tools` -> `Find Duplicates...`** to review groups of duplicate
images side by side and clean them up.
The **`Mode`** dropdown (remembered between sessions) switches the
dialog between two kinds of duplicates:

- **`Duplicates`** (the default) finds loaded images with
  **byte-for-byte identical content** — the same file saved more than
  once.
  Scanning uses the same content hash the app already computes for
  [duplicate detection](#duplicate-files), so it is instant even for
  large folders — no image is re-read or decoded — and it runs
  automatically when the dialog opens.
- **`Near Duplicates`** finds images that *look alike* — near-identical
  files, such as generations of the same prompt with small variations —
  using a perceptual hash of each image's contents.
  Pressing **`Scan`** hashes every image that has no cached hash yet
  (each such image is decoded once; later scans use the cache).
  - **`Max pHash difference`** (0–100, default `6`) — images join a
    group when their perceptual hashes differ by at most this many bits,
    so lower is stricter. Moving the slider changes nothing until you
    press `Scan` again.
  - **`Match mirrored versions`** — also compare the left-right flipped
    version of each image, so a mirrored copy is grouped with its
    original.
    Like the slider, it takes effect on the next `Scan`.
  - **`Clear similarity cache`** — delete the cached perceptual hashes,
    so the next scan re-decodes and re-hashes every image.
    (Ignored groups are kept.)

Grouping in `Near Duplicates` mode is non-transitive: an image joins a
group only if it is within the threshold of that group's
**representative** (the image the group is built around), so a chain of
mutually similar images is not collapsed into one giant group.

**`Scope`** — which images to scan: `All images`, `Filtered images`, or
`Selected images` (remembered between scans).

### Choosing the images to keep

Each group shows its images as cards with their name, resolution, file
size, modified date and tag count.
The cleanup actions below apply to the images you do **not** keep, so
pick the keepers first:

- **Clicking anywhere on a card** (except its thumbnail) changes that
  image's kept state: in `Duplicates` mode it selects the image as the
  group's keeper, in `Near Duplicates` mode it toggles the image's
  `Keep` check box.
- In **`Duplicates`** mode each group keeps **exactly one** image.
  The cards carry an exclusive **`Keep`** radio, checked on the image
  picked by the keep rule (below) when the group is built; the kept
  image is marked **Kept** and the others **Identical file**.
- In **`Near Duplicates`** mode a group can keep **one or more**
  images — or none: uncheck them all to act on the whole group.
  The cards carry **`Keep`** check boxes, checked on the images you
  previously kept (or on the group's representative if you haven't
  made any picks in the group yet), and the **`Select all`**
  button in a group's header keeps every image of the group at once.
  Each card also shows how far the image is from the representative
  (`pHash difference: N / 256`, or `mirrored: N / 256` when the
  mirrored version is the better match).
  - **`Shift`+click a card** to make that image the group's *only*
    kept image: it is checked and every other image of the group is
    unchecked.
- Kept images are outlined in the group.
  In **`Near Duplicates`** mode your kept choices are **remembered by
  the image's content** (the same hash that identifies the file for
  [tag storage](#tag-and-description-storage)), so they survive
  closing and reopening the dialog, switching modes, and a new scan:
  each group is re-seeded from your remembered picks (an image you
  explicitly kept stays kept, one you explicitly un-kept stays
  un-kept, and otherwise the group's representative is kept). When you
  delete or move images, their remembered picks are forgotten, so a
  stale decision cannot resurface for a byte-identical file you load
  later (`Clear group data` forgets them all at once).
  In **`Duplicates`** mode your kept choices live in the dialog only
  — a new scan or a mode switch resets them — but they survive the
  rest of the dialog's regrouping (toggling `Show ignored`, re-applying
  a threshold), so you can keep adjusting picks while you work through
  the list.

**`Keep in each group`** — how the kept image is picked automatically:
`Largest resolution`, `Largest file`, `Newest file` or `Oldest file`
(compares the modified date shown on each image), or `Most tags`.
**`Apply to all groups`** re-picks the keeper in every group: in
`Duplicates` mode it re-checks the keep rule's pick, in `Near
Duplicates` mode it resets each group to the single best image under
the rule (unchecking the other images you had kept).

### Cleaning up

The **`Other images:`** buttons act on every non-kept image of every
group that is not ignored, and each group's header carries its own
**`Delete (n)`** and **`Move (n)`** buttons that do the same for that
one group alone (`n` is how many of the group's images are not kept —
uncheck all the group's `Keep` boxes to act on the whole group).
Everything below applies to both:

- **`Delete to Recycle Bin`** / a group's **`Delete (n)`** — moves the
  images (and any `.txt` caption files next to them) to the Recycle Bin.
- **`Move to folder...`** / a group's **`Move (n)`** — moves them to a
  folder you choose. Existing files are never overwritten (a colliding
  name gets a numeric suffix, `b.jpg`, `b_1.jpg`, ...), captions travel
  with their images, and a caption shared by two images is copied
  rather than moved, so the image that stays keeps its tags.
- **`Tag as "duplicate"`** — tags the images `duplicate` for later
  review (a global action only; there is no per-group version of it).

**`Copy the tags of the other images to the kept image`** — checked,
the tags of the images being deleted, moved or tagged are copied to
the kept image first — to *every* kept image, when a group keeps
several.
In `Duplicates` mode with database storage, this option and `Tag as
"duplicate"` are disabled, because the copies of an exact duplicate
share one tag record there: tagging one copy would tag every copy of
the group.
(`Near Duplicates` groups are different files with different records,
so both work in every storage mode there.)

After a delete or move, the main image list is reloaded in the
background. The `Other images:` buttons also clear the dialog's
results — click `Scan` again to check what remains. A group's own
buttons remove only that group from the list (your place in the list is
preserved), so you can work through the groups one by one; the other
groups stay until you click `Scan`.

### Ignoring groups

- **`Ignore this group (leave all its images untouched)`** — the
  checkbox in each group's header excludes the whole group from the
  action buttons.
  The ignore is remembered, so the group comes back ignored on the
  next scan.
- **`Show ignored`** (on by default) keeps ignored groups visible in
  the list, rendered in black and white so they clearly read as "not
  to be acted on"; with it off, an ignored group is hidden from the
  list right away.
- **`Clear group data`** — forget every ignored group and every
  remembered keep selection (both modes), and clear the current results:
  the next scan starts from a blank slate. The cached perceptual hashes
  are kept, so the next scan re-decodes nothing.

### Looking at a group

- **Click a thumbnail** to open a large viewer of the group (clicking
  anywhere else on the card changes that image's kept state): zoom
  with the mouse wheel or `+`/`-` (also `Ctrl`+`+`/`Ctrl`+`-`), drag to
  pan, and `0`/`Ctrl`+`0` or a double-click to reset the view (stepping
  through the group keeps the zoom, so the same detail can be
  compared).
  `←`/`→` step through the group, `G` toggles a grid of the whole
  group (a double-click or `Enter` opens the shown cell in the single
  view), `K` or `Enter` keeps the shown image — or un-keeps it, in
  `Near Duplicates` mode — back in the results, `F11` toggles full
  screen, and `Esc` leaves full screen or closes the viewer.
- Mouse-wheel scrolling over a group's row scrolls the results list;
  `Shift`+wheel scrolls along the row.
- Large results are shown in pages (**`Show next 100 groups`** button),
  and large groups show their first 12 images until you expand them
  with the **`+N more`** tile.

## Acknowledgments

The "tagging variant images" feature and the Find Duplicates dialog were
developed with reference to code in
[tagui-plus](https://github.com/Overtime-Artist/taggui-plus#tagging-variant-images)
by Overtime-Artist.
