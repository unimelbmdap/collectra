# Plan: a Collectra MCP for building pipelines

Status: agreed 2026-12-07. Phase 1 (1a–1f) done 2026-12-07; phase 2 next.

## Goal

A collection curator who is not a programmer describes what they want in plain
words ("find the label on each sheet and read the collector, date and
locality") and Claude, through a Collectra MCP server, builds the pipeline,
explains it, edits it when asked, and tries it on a sample image.

## Decisions

| Question | Decision |
|---|---|
| Same server as the per-pipeline MCP, or a new one? | A new **builder** server in the same package (`collectra/mcp_server/`), started with `collectra mcp`. The per-pipeline results server (`<pipeline> mcp`) stays as it is. The two share code: the builder reuses `PipelineResults` to read try-run results. |
| How are tasks found? | Python entry points, group `collectra.tasks` (also `collectra.resources` and `collectra.examples`). Collectra registers its own tasks the same way, so built-in and pip-installed tasks are treated alike. |
| Where are settings described? | `pydantic.Field(description=...)` on each setting, so `model_json_schema()` gives a JSON Schema the MCP can pass on as it is. |
| How is the YAML edited? | With `ruamel.yaml` (round-trip mode), so comments, key order and block strings survive an edit. |
| Can the builder run a pipeline? | Yes, on a single sample, only when the user agrees, because a run can cost API money or GPU time. The tool says what it will cost in plain words before running. |
| Old type names after moving tasks to other packages (e.g. `collectra_yolo`) | Out of scope: handled in that refactor separately. |

## How the pieces fit

```
                 entry points (collectra.tasks / .resources / .examples)
                 from collectra, collectra_yolo, any pip-installed package
                                     │
                                     ▼
 collectra/registry.py ──► TaskCard, ResourceCard, Example   (phase 1, 3)
                                     │
 collectra/pipelines/definition.py ──► PipelineDefinition:   (phase 2)
     load / add / update / remove / validate / save (ruamel.yaml)
     with an edit log and undo
                                     │
                                     ▼
 collectra/mcp_server/builder.py ──► the builder MCP server  (phase 4)
     guide, task catalogue, examples, edits, validation, drawing, try-runs
```

Every layer below the MCP server can be used without it: the registry has a
`collectra tasks` command and the definition class is a normal Python API. The
MCP server is a thin layer, and most of the tests are on the layers below.

---

## Phase 1: Task registry and task cards

### Done (2026-12-07)

- 1a–1d as below: `collectra/registry.py`, `collectra/tasks/metadata.py`,
  `collectra/cards.py`, `collectra/app.py` (`collectra tasks [NAME]`), entry
  points in `pyproject.toml`. Tests: `tests/unit/test_task_registry.py`,
  `test_task_cards.py`, `test_cli_tasks.py`.
- Category labels, as built: `find regions`, `classify`, `prepare images`,
  `read text`, `extract fields`, `tidy text`, `other`.
- `Requirement` kinds: `install`, `trained model`, `API key`, `costs money`,
  `GPU`, each with a plain-language detail.
- Entry point names are the YAML `type` (`"collectra.LLM" =
  "collectra.tasks.llms:LLM"`); `resolve_task("LLM")` also finds it.
- Every task now has its own docstring (five inherited a wrong one); the
  shared `Task` settings and `output_extension` have `Field` descriptions.

### 1a. Entry points

- Add `[project.entry-points."collectra.tasks"]` to `pyproject.toml` with every
  public task, by its current name only (no "former name" aliases from
  `_EXPORTS`). Same for `collectra.resources` (`EntityLookup`).
- `collectra/registry.py`:
  - `task_entries() -> dict[str, EntryPoint]`: reads
    `importlib.metadata.entry_points(group="collectra.tasks")`. Lists without
    importing anything, so it is fast and works without torch installed.
  - `load_task(name) -> type[Task]`: imports one task. A task whose package or
    extra is missing gives a clear error naming what to install (the
    entry point's distribution tells us the package).
  - The name a pipeline file uses for a task (`type:`) is the importable path
    the YAML loader already accepts, e.g. `collectra.LLM` or
    `collectra_yolo.ObjectDetectorYOLO`. The card shows it.
- Test that every class in `collectra.tasks._EXPORTS` (minus the aliases) has
  an entry point, so the two lists cannot drift apart.

### 1b. Task metadata

On `Task` (inherited, overridden by each task):

| Attribute | What it is |
|---|---|
| docstring, first line | The one-line summary (already used for `description`). |
| docstring, body | Plain-language "what it does and when to use it", including how outputs are named (a detector: one output per class; an LLM: one per field). |
| `Field(description=...)` | Each setting. Moved out of the docstrings' `Attributes:` sections. |
| `category: ClassVar[str]` | One of: `find regions`, `classify`, `read text`, `extract fields`, `tidy and match`, `output`, `other`. |
| `requires: ClassVar[list[Requirement]]` | What the task needs before it can run: `trained_model` (and whether it can be trained from annotations in Collectra), `api_key` (and the provider), `costs_money`, `gpu`, `extra` (the pip extra, e.g. `ml`). |
| `example: ClassVar[str]` | A minimal YAML entry for the task, as a curator's pipeline would hold it. |

Input and output artefact types come from the type hints of `run()`, via
`utils/get_types.py` (e.g. `run(self, *args: Image) -> list[ImageCrop]`).

### 1c. Task cards

- `TaskCard` (pydantic model) built from a task class: `type`, `summary`,
  `details`, `category`, `inputs` (artefact types; whether `name+` is
  accepted, from `accepts_many`), `outputs`, `settings` (JSON Schema of the
  task's own fields, leaving out runtime fields such as `pipeline` and
  `context`), `requires`, `example`, `package`.
- A short card (type, summary, category, requires) for listing; the full card
  for one task.
- Tests:
  - Every registered task gives a card.
  - Every setting of every task has a description (stops new settings from
    going in undocumented).
  - Every task's `example` parses, validates as that task, and uses only real
    settings.
  - Every task has a category.

### 1d. `collectra tasks` command

A top-level command (it needs no pipeline) that prints the catalogue as a
`rich.table.Table`: name, category, summary, needs. `collectra tasks NAME`
prints one task's card. This is useful on its own, and it lets us check the
cards by eye before the MCP exists.

### 1e. Moving settings to `Field(description=...)`

Done 2026-12-07. Every task's settings are pydantic fields with
descriptions, and so are EntityLookup's; no task card has an `Attributes:`
section. `tests/unit/test_task_cards.py` checks, for every task, that each
setting is described and that its example uses only declared settings.
Cards list a task's own settings first and mark required ones.
Runtime state (`original_model_path`) is `exclude=True`, so it is not
listed. `LLMCanonicaliser.threshold` was never used and is no longer
declared; old pipelines that set it still load.


Found while doing 1a–1d: most tasks do not declare their settings as pydantic
fields at all. LLM, LLMCanonicaliser, the OCR tasks, the classifiers, the
segmenters, the line detectors and ConcatenateText read them from `**kwargs`
in `__init__`, so their cards list only the shared settings. So 1e is step 6
of the pydantic model refactor: declare each task's settings as class-level
fields (with validators where `__init__` checks values now), with
descriptions, then remove the `Attributes:` section from the docstring.
Watch for subclasses that re-declare a field (`batch_size` in RF-DETR and
YOLO, `collective` in ConcatenateText): that drops the base description.

Also add then: a test that an example uses only declared settings, and that
every setting of every task has a description.

This touches every task module. Do it task by task, each
with the 1c test switched on for that task, and run black on the touched
files only (the repo is not black-clean). Order: `LLM`, `LLMCanonicaliser`,
`EntityLookup`, the detectors, the classifiers, OCR, line detection, text
tasks.

### 1f. Task reference in the docs

Done 2026-12-07: `collectra/sphinx.py` (in `docs/conf.py`'s extensions),
with `.. collectra-task:: TYPE` (option `:no-description:`, used on pages
that already say what the task does) and `.. collectra-tasks::` (the table
on the tasks index). Every task page has a Settings section built this way;
the hand-written settings lists on the detector and SAM 3 pages are gone.
`mkdocs.sh` installs Collectra with `--with-editable .`. Model settings typed
`Any` are `ModelSetting`, which the schema shows as a string.

A Sphinx directive, `.. collectra-task:: collectra.ObjectDetectorRFDETR`,
that renders a card (summary, needs, takes and makes, settings table,
example) inside each hand-written page in `docs/tasks/`, so those parts
cannot drift from the code. The guides and command docs stay hand-written.
`mkdocs.sh` builds without installing Collectra (`uv tool run` with Sphinx
only); it will need the project installed too (e.g. `--with-editable .`).
The core dependencies are enough: task modules import without torch.

---

## Phase 2: Editing pipeline definitions

`collectra/pipelines/definition.py`: `PipelineDefinition`, the pipeline file
as data, separate from the runnable `Pipeline`.

- `load(path)` / `save()` with `ruamel.yaml` round-trip mode. Test: loading
  and saving Grapto's `pipeline.yaml` (a copy in `tests/data`) without edits
  gives the same bytes, comments included.
- `create(folder, name, description, ext)`: a new folder holding a
  `pipeline.yaml` with the `type: collectra.Pipeline` entry.
- `add_task(name, type, input, output, settings, comment=None)`,
  `update_task(name, **changes)`, `rename_task`, `remove_task`; the same for
  resources and shared values (`llm: claude-sonnet-5-5`). Each edit checks the
  settings against the task's schema before writing.
- `validate() -> list[Problem]`: each `Problem` has a severity, the entry it
  is about and a plain-language message. The checks:
  - an unknown task type, or one whose package is not installed
  - an unknown setting, or a wrong value for a setting
  - an input that no task or root artefact makes
  - an output name used twice
  - a cycle
  - an input whose artefact type the task cannot take (from the `run()` hints)
  - a missing model file or lookup file
  - a missing API key for an LLM's provider (using `PipelineEnv`)
  - a task that needs a trained model that is not there yet
- An edit log, `pipeline_edits.yaml` next to the pipeline: when, what changed
  (old and new entry) and the reason given. `undo()` reverses the last edit.
  Before the first edit of a session, a copy of `pipeline.yaml` is kept.
- `draw() -> bytes`: a PNG of the graph, reusing the graphviz rendering that
  already exists in `Pipeline`.

---

## Phase 3: An examples library

Yes, the MCP should have examples, at two levels:

1. **Task snippets**: the `example` ClassVar on each task (phase 1b), showing
   how to write that one entry.
2. **Recipes**: small, complete, commented pipelines showing a pattern that
   uses several tasks together. A curator rarely asks for a task; they ask for
   an outcome, and a recipe is the closest thing to "this is how we did that
   before".

### Recipes to start with

| Recipe | Shows |
|---|---|
| `read-a-label` | One image → LLM with several outputs (one field each). The smallest useful pipeline. |
| `find-then-read` | Detector → crops → LLM reading each crop. `orient`. Needs a trained detector. |
| `find-without-training` | SAM 3 or an LLM finding regions with no training data. |
| `classify-then-route` | Classifier outputs used as the inputs of different readers (handwritten vs printed). |
| `match-to-a-list` | `EntityLookup` from a text file + an LLM using it as a tool, `answer_from`. |
| `match-to-a-catalogue` | `EntityLookup` from a spreadsheet with `id_column` and `card`; answering with an IRN. |
| `combine-many` | A `name+` input: one task taking all crops at once (e.g. several annotations on a sheet). |
| `shared-settings` | Top-level `llm:` and `system_prompt:` values used by several tasks. |

Later: a sanitised version of Grapto as a full real-world example, with no
private paths, model files or catalogue data.

### Form

- Each recipe is a folder: `pipeline.yaml` (heavily commented: the comments
  are the explanation) and `recipe.yaml` with `title`, `summary`,
  `when_to_use`, `tasks` used, `requires`, and an optional sample image.
- They ship in the package at `collectra/examples/` and are found through a
  `collectra.examples` entry point that names a folder, so other packages
  (e.g. `collectra_yolo`) can ship their own recipes the same way they ship
  tasks.
- `Example` model and `examples()` / `example(name)` in `registry.py`.
- `collectra examples` command, as for tasks.
- Tests: every recipe loads as a `PipelineDefinition`, validates with no
  errors (ignoring missing model files, which recipes do not ship), and only
  uses registered tasks. This keeps the recipes up to date as tasks change.
- The builder can start a new pipeline from a recipe
  (`new_pipeline(..., from_example=...)`).

---

## Phase 4: The builder MCP server

`collectra/mcp_server/builder.py`, started with `collectra mcp [FOLDERS...]`
(the folders where it may create and edit pipelines, as the results server
limits its roots).

### Guide

`collectra/mcp_server/guide.md`, written once from
`docs/design_principles.rst`, explaining:
- a pipeline is a DAG of tasks and artefacts
- the artefact types: Image, ImageCrop, Text, Link
- wiring by input and output names, and `name+`
- resources, and shared top-level values
- results folders (pages)
- training versus running
- how to talk to curators: plain words, say what a choice costs or needs
  (training data, API key), and never edit without saying what changes

The short version goes in the server instructions; the full text is served by
a `collectra_guide` tool, since clients do not reliably read MCP resources.

### Tools

| Tool | Read only | Does |
|---|---|---|
| `collectra_guide` | yes | The full guide. |
| `list_tasks(category="")` | yes | Short cards for the installed tasks. |
| `describe_task(type)` | yes | The full card: settings schema, inputs, outputs, needs, example. |
| `list_resource_types` / `describe_resource_type` | yes | The same for resources. |
| `list_examples` / `read_example(name)` | yes | Recipes, with their commented YAML. |
| `list_pipelines(folder)` | yes | The pipelines in a folder. |
| `read_pipeline(folder)` | yes | The YAML, a summary of the graph, and the validation problems. |
| `new_pipeline(folder, name, description, ext, from_example="")` | no | Creates a pipeline. |
| `add_task` / `update_task` / `rename_task` / `remove_task` | no | Structured edits, each with a `reason`; each returns the problems left after it. |
| `add_resource` / `update_resource` / `remove_resource` | no | The same for resources. |
| `set_value(name, value)` | no | A shared top-level value. |
| `validate_pipeline(folder)` | yes | The problems, in plain words. |
| `draw_pipeline(folder)` | yes | An image of the graph. |
| `list_pipeline_edits(folder)` / `undo_edit(folder)` | no | The edit log, and reversing the last edit. |
| `estimate_try(folder, sample)` | yes | What a try-run would need and cost. |
| `try_pipeline(folder, sample)` | no | Runs on one sample (after the user agrees) and returns the page; the results are read with the shared `read_page` / `view_image` code. |

No tool takes a whole YAML document: every change goes through a checked edit.

### Tests

- Unit tests on each tool through the `MCPServer` (as in
  `tests/unit/test_mcp_server.py`), using a dummy task package registered
  with an entry point in a test fixture, to check that third-party tasks show
  up.
- An integration test that builds `read-a-label` from nothing with the tools
  and gets a pipeline that validates.

---

## Phase 5: Previews and getting it to curators

- Live preview: when the GUI is open, it shows the graph of the pipeline
  being edited and updates after each edit (in the way `gui_show` works for
  results).
- Install: one command, `collectra mcp install`, which adds the server to
  Claude Desktop's config (or a Desktop extension bundle), printing what it
  did with rich.
- Curator-facing docs page: what to ask for, what it can and cannot do yet.

## Open questions

- Which app curators will use: Claude Desktop, or the existing GUI's
  assistant link? This decides phase 5.
- Training from the MCP: a curator who needs a detector needs annotated
  images. For now the builder only says what is needed; guiding annotation
  and training could be a later phase.

## Working rules

- Tests first, 100% coverage (`coverage run -m pytest ; coverage report`).
- Black on touched files only.
- Rich for every command's output.
