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
