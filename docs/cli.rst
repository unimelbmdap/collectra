================================
Command Line Interface Reference
================================

The CLI is built from the tasks and artefacts in the selected pipeline. Supply
``--pipeline`` with a YAML file or a directory containing ``pipeline.yaml``.
Use these commands to inspect the options available for your pipeline::

    collectra --pipeline pipeline.yaml --help
    collectra --pipeline pipeline.yaml run --help
    collectra --pipeline pipeline.yaml task --help
    collectra --pipeline pipeline.yaml artefact --help

Run a pipeline over images, or run one configured task::

    collectra --pipeline pipeline.yaml run images --output results
    collectra --pipeline pipeline.yaml task detect_lines run results/page001.collectra

Replace ``detect_lines`` with a task name from your YAML configuration. Task
commands expose their own help, including backend-specific training options::

    collectra --pipeline pipeline.yaml task classify train --help

See :doc:`quickstart` for complete pipeline and training examples.

Partitioning results
--------------------

Installed pipeline commands expose ``partition`` directly::

    htr partition results --train 80% --validation 20% --seed 42
    htr partition results --train 0.8 --val 0.1 --test 0.1
    htr partition results --partition training=80% --partition heldout=20%

The equivalent generic command is::

    collectra --pipeline pipeline.yaml partition results --train 80% --validation 20%

Inputs may be individual result folders, ``results.yaml`` files, or parent
directories. Parent directories are searched recursively using the pipeline's
result extension. Duplicate results are handled once. Values may be percentages,
fractions or integer counts; use one format throughout, with a total of at most
100%, 1 or the number of results respectively. At least one partition is required.
``--val`` assigns the label ``val``; ``--validation`` assigns ``validation``.
Custom labels use repeated ``--partition NAME=VALUE`` options.

The command updates the ``partition`` of the ``results`` entry (the file's
header) in each selected result. Results left over after the specified allocations keep their existing
partition. Inputs are sorted before shuffling, so a fixed seed reproduces the
same assignment for the same set of results.

Environment variables
---------------------

A pipeline can keep environment variables, such as API keys, for the user who
runs it. They are stored outside the pipeline, in the user's config folder, in
a file named after the pipeline (``~/.config/collectra/env/hespi.yaml`` on
Linux, ``~/Library/Application Support/collectra/env/hespi.yaml`` on macOS),
which only that user can read. Every time the pipeline is loaded, its variables
are put into the environment::

    hespi env set ANTHROPIC_API_KEY             # asks for the value without showing it
    hespi env set HF_HOME /data/scratch/hf      # or give the value
    hespi env set ANTHROPIC_API_KEY --private   # keep it in the system keyring
    hespi env show                              # --reveal shows private values
    hespi env set HF_HOME /data/hf --override   # use it even when the shell sets one
    hespi env override HF_HOME --off            # switch override off (or on, without --off)
    hespi env delete HF_HOME
    hespi env clear                             # asks first; --yes does not

Typing a value at the prompt keeps it out of the shell's history. ``--private``
keeps the value in the operating system's keyring (the macOS Keychain, Windows
Credential Manager or the Linux Secret Service) and writes only its name to the
file; ``show`` masks it. Machines without a keyring service, such as most
cluster nodes, cannot store private values: ``set --private`` says so rather
than writing the value to the file.

A variable already set in the shell takes precedence over the stored one, so a
job script can still change it. A variable stored with ``--override`` takes
precedence over the shell instead; deleting it, or switching its override off,
brings the shell's value back. Loading the pipeline, ``env set`` and
``env show`` all say when the shell's value and the stored one differ. ``set``
restates a variable in full, so give ``--private`` and ``--override`` again when
changing a value that has them.

The generic form of these commands is
``collectra --pipeline pipeline.yaml env ...``; in Python, ``pipeline.env``
gives the same operations. The GUI shows them under :ref:`Settings <gui-settings>`.

Opening results in the GUI
--------------------------

Pass optional positional paths to populate the item list at startup::

    collectra --pipeline pipeline.yaml gui first.collectra second.collectra/results.yaml
    palynomorph gui predictions/*.palynomorph

Inputs can be result folders, files inside a result folder (such as
``results.yaml``), parent directories containing result folders with the
pipeline's extension, or raw input files and folders of them, such as images.
Items retain argument order; parent-directory children are sorted, and duplicate
folders appear only once. The first item opens automatically. Opening a raw
input creates a page for it, as described under :ref:`gui-open-images`, and
prints a one-line summary in the terminal. An input the pipeline does not accept
is skipped when another input opened a page; if nothing opened, it is an error.

Without paths, ``gui`` opens with the folder picker as before. ``--debug`` can
be used with or without input paths. The Python equivalent is::

    pipeline.launch_gui("first.collectra", "second.collectra", debug=True)

Generating a pipeline README
----------------------------

Every pipeline exposes a ``readme`` command::

    grapto readme ./grapto/README.rst

Or use Collectra with a pipeline file::

    collectra --pipeline pipeline.yaml readme README.rst

The command generates a user guide with capabilities, a contents list,
quick-start commands, task requirements and models, output definitions and
resources. A pipeline logo is included when available. No model inference runs.

The README contains no DAG or technical task listing and needs no Graphviz.
It creates only the requested RST file. Add ``--html`` to request an additional
styled HTML copy with local images embedded::

    hespi readme README.rst --html

Diagrams and complete task wiring are part of the Sphinx documentation instead.

Generated sections have named comment tags. To replace a section with your own
text and preserve it when regenerating, change both tags to ``manual``::

    .. collectra:manual-begin overview

    My description of the pipeline.

    .. collectra:manual-end overview

Keep the section name (``overview`` in this example). Change the tags back to
``generated-begin`` and ``generated-end`` to resume automatic updates. Text
outside tagged sections is preserved too. New generated sections are appended.
Unclosed, nested, mismatched or duplicate tags cause an error before files are
written. Obsolete generated workflow and task-list sections are removed when
regenerating an older README; manually tagged sections are preserved.

Pipeline Sphinx documentation
-----------------------------

Install Sphinx support with ``pip install "collectra[docs]"`` and install the
Graphviz system executable (``dot``). Then build and serve a pipeline's docs::

    hespi docs

The command generates sources in a temporary directory, builds them using
Sphinx, opens the local site in your browser and serves it on ``127.0.0.1``.
Press Ctrl+C to stop the server; temporary sources and HTML are then removed.
No LLM calls, inference or model downloads are performed.

Save the generated Sphinx project as well::

    hespi docs --output-sphinx ./docs

The project includes ``conf.py``, a user guide, overview and full DAGs,
separate Tasks and Artefacts pages, and local styling and branding. Graphviz source is
embedded in the Sphinx RST; Sphinx renders SVG images during the HTML build.
Built HTML is in ``./docs/_build/html``. The exported sources can also be built
independently with ``sphinx-build -b html ./docs ./docs/_build/html``.

The Tasks page is an index linking to a separate page for every configured task.
Each page includes an example run command, prerequisites, artefact links,
requirements and platform restrictions. Available CLI commands (including run,
train and evaluate where supported) show their actual help, options and defaults.
Defaults inherited from pipeline settings are included where the CLI uses them.
No task is instantiated and no command is executed to obtain this help.

For downstream tasks, examples use an existing results folder: missing upstream
artefacts are not generated by a task-only run. ``--force`` replaces only that
task's outputs; it does not refresh downstream results. Pipeline settings that
are not CLI options must be changed in the pipeline definition.

The Artefacts page lists external inputs, intermediate artefacts and
terminal outputs, including inferred types, configured field descriptions, and
links to producing and consuming tasks. Inferred types describe what task
signatures permit, not observed inference results.

Read the Docs is the default theme. Choose another theme with ``--theme``::

    hespi docs --theme readthedocs
    hespi docs --theme alabaster
    hespi docs --theme classic --output-sphinx ./docs --no-serve

``sphinx_rtd_theme`` is an alias for ``readthedocs``. Other supported built-in
themes are ``nature``, ``sphinxdoc``, ``scrolls``, ``agogo``, ``traditional``,
``haiku``, ``pyramid`` and ``bizstyle``. The ``collectra[docs]`` extra includes
the Read the Docs theme. The chosen theme is recorded in the exported
``conf.py`` so independent builds use it too.

For generation and building without a server::

    hespi docs --output-sphinx ./docs --no-serve

``--no-serve`` requires ``--output-sphinx`` so its output is retained.
``--no-open-browser`` serves without launching a browser. ``--port 8000`` chooses
a specific port; the default, 0, selects an available port. Only the built HTML
directory is served, not the pipeline or source data.

Repeated exports replace files marked as generated by Collectra. Existing user
files at those paths are refused before any source file is overwritten; choose
another output directory for an existing custom Sphinx project. Extra files are
left alone. To customise generated descriptions, use the metadata below.

Customising the generated guide
--------------------------------

Add a ``readme`` mapping inside the pipeline declaration. These values describe
the documentation only; task execution is unchanged::

    MyPipeline:
      type: collectra.Pipeline
      ext: mine
      version: 1.0
      readme:
        capabilities:
        - Read labels and preserve their original text.
        installation: Install the pipeline and its trained models.
        input_formats: [.jpg, .png, .tif]
        api_keys: [ANTHROPIC_API_KEY]
        requirements:
        - Obtain the trained detector weights from the project maintainers.
        output_groups:
          Specimen record:
            locality: Collecting place as explicitly stated on the labels.
            collection_date: Collection event date at its supported precision.
        policies:
        - Leave unresolved dates empty and retain their original transcription.
        example:
          locality: Example collecting place
        workflow_groups:
          Reading: [reader]

``workflow_groups`` lists task names and overrides their default category groups
in the Sphinx DAG overview.
``output_groups`` provides user-facing field descriptions, including intermediate
fields consumed by later tasks. Without it, outputs are grouped by producing task;
consumed outputs are still documented. ``example`` is labelled illustrative,
not presented as an actual inference result. Descriptions fall back to task-class
documentation when a task has no configured description. ``api_keys`` contains
variable names only, never key values. Optional ``logo_url`` is a public URL for
the pipeline logo.
