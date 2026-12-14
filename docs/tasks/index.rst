Tasks
=====

Tasks transform artefacts. Choose a task class in ``pipeline.yaml``, give it a
name, and connect its ``input`` and ``output`` artefact nodes. Commands use the
configured name, not the class name:

.. code-block:: bash

    collectra --pipeline pipeline.yaml task --help
    collectra --pipeline pipeline.yaml task detect_lines --help
    collectra --pipeline pipeline.yaml task detect_lines run --help

A task runs once for each artefact of its input, or once for each combination
of the artefacts of its inputs that belong together (an artefact made from
another goes with it). Write ``+`` after an input's name to give the task all
the artefacts of that input at once instead, as one list: ``input: [genus+,
age+]`` runs the task once per page with every genus and every age on it. A
list holds the artefacts that belong with the rest of the run, and may be empty.
Only tasks that can take a list accept the mark, such as :doc:`llm`; any other
task says so when the pipeline loads.

.. toctree::
   :maxdepth: 2

   object_detection
   image_segmentation
   line_detection
   image_classification
   ocr
   barcode
   llm
   canonicalisation
   image_orientation
   text

All tasks
---------

Every task installed with Collectra, and with any other package that adds
tasks. Each task's page has its settings.

.. collectra-tasks::

Command overview
----------------

.. list-table:: Built-in task commands
   :header-rows: 1
   :widths: 65 35

   * - Task class
     - Commands
   * - ObjectDetectorYOLO
     - ``run``, ``train``
   * - ObjectDetectorRFDETR
     - ``run``, ``train``
   * - ObjectDetectorDETR
     - ``run``, ``train``
   * - ObjectDetectorSam3
     - ``run``, ``train``
   * - ImageSegmenterSam3
     - ``run``, ``train``
   * - ImageSegmenterRFDETR
     - ``run``, ``train``
   * - ImageSegmenterYOLO
     - ``run``, ``train``
   * - LineDetectorRLSA
     - ``run``
   * - LineDetectorSurya
     - ``run``
   * - ImageClassifierYOLO
     - ``run``, ``train``
   * - ImageClassifierTorchvision
     - ``run``, ``train``
   * - ImageClassifierHuggingFace
     - ``run``, ``train``
   * - BarcodeReader
     - ``run``
   * - OCRSuraya
     - ``run``
   * - OCRHuggingFace
     - ``run``, ``train``
   * - LLM
     - ``run``
   * - LLMCanonicaliser
     - ``run``
   * - ImageOrienter
     - ``run``
   * - ConcatenateText
     - ``run``

Running tasks
-------------

Every task supports ``run INPUTS...`` and ``run --help``. Shared options are
``--output``, ``--verbose``, ``--usage``, and ``--render``. ``--usage`` records
LLM token usage when supported, and ``--render`` requires Graphviz.
Task-level ``run`` executes only the selected task. Its input artefacts must be
present in the supplied results, or be the root image supplied as a raw file.

To execute a task and then its downstream tasks, use the pipeline command:

.. code-block:: bash

    collectra --pipeline pipeline.yaml run results/page001.collectra --task detect_lines

Collection execution and batching
---------------------------------

When a pipeline runs on multiple images or result folders, it follows the task
DAG in topological order: each task processes every input before any of its
successors starts. Starting at a named task includes only that task and its
downstream tasks. Task-level ``run`` still runs only the selected task, and
single-image runs follow the same dependency order for that image. A task is
executed once per page per run, including when ``--force`` replaces existing
outputs at a join of several branches.

Results are saved between tasks, so existing outputs can be resumed and are
skipped unless ``--force`` is supplied. A failed task blocks its descendants on
that page for the remainder of the run, including when old output was restored;
independent branches and other pages continue.

Set ``batch_size`` on each task to control how many files it gathers at once.
Tasks with a batching implementation precompute those files' inputs together:
object detectors can use model batches, while LLM tasks send concurrent
requests limited by their ``batch_size``. Tasks without batching support still
run individually. Changing scheduling alone does not enable model batching.
No whole-collection image or prediction cache is required.

.. code-block:: yaml

    label_reader:
      type: collectra.LLM
      input: label
      output: label_text
      model: YOUR_MODEL_IDENTIFIER
      batch_size: 8
      template: "Transcribe the label: {label}"

Each task has a progress bar such as ``Task 3 of 8 · label_reader``.
The task position counts the scheduled tasks in DAG order, including ones
skipped on this platform or because they already have outputs. ``5/15`` means
five of fifteen inputs have been checked for this task, including files skipped or blocked by
an earlier failure; it is not a count of successfully completed specimens.
During model prefetch the bar says ``Running batch of N inputs``. The task
finishes all its batches before the next task starts. The remaining-time
estimate applies to the active task, not the entire pipeline.

The pipeline's ``--batch`` option is separate: it requests the provider's
asynchronous batch service for supported LLM tasks, potentially reducing cost
but increasing turnaround time. It does not mean ordinary concurrent requests.
Stop requests prevent later tasks and batches from starting; an in-flight
prefetch finishes before control returns to the scheduler.

A task can restrict the operating systems on which it executes with
``platforms: [linux]`` (also ``darwin`` for macOS and ``win32`` for Windows).
The default empty list allows every platform. The pipeline skips both prefetch
and execution on other systems without saving a fabricated empty output, so a
later run on a supported machine can fill in the missing result. Existing
outputs remain available. This does not check installed backends or GPU access.

Put ``save_usage: true`` in the pipeline's declaration to save per-task LLM
usage to each page's ``usage.yaml`` without supplying ``--usage`` every time.
Numbers accumulate across runs; the terminal summary still reports only the
current run. This setting does not turn on provider batch APIs.

Training tasks
--------------

Only the detection and classification tasks listed above expose ``train``.
Training consumes annotated Collectra result directories. Options differ by
backend; use the particular task's ``train --help``. Torchvision and Hugging Face
classifiers support opt-in experiment logging with ``--wandb``. RF-DETR exposes
``--no-wandb`` to disable its default logging.

Training updates the task's model in the pipeline and retains training logs by
default. See :doc:`../quickstart` for preparing annotations and a complete
training example. Evaluation and image extraction are
:doc:`artefact commands <../artefacts/index>`, not task commands.
