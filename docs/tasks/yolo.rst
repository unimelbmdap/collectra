YOLO tasks
==========

The YOLO tasks are in a separate package,
`collectra_yolo <https://github.com/unimelbmdap/collectra_yolo>`_, because
Ultralytics is licensed under AGPL-3.0 and Collectra is Apache-2.0. See
:doc:`../licensing` for what that means.

.. list-table::
   :header-rows: 1
   :widths: 35 40 25

   * - Task
     - What it does
     - Former names
   * - ``collectra_yolo.ObjectDetectorYOLO``
     - Finds regions of an image, such as labels
     - ``collectra.ObjectDetectorYOLO``, ``collectra.ObjectDetectionYOLO``
   * - ``collectra_yolo.ImageClassifierYOLO``
     - Sorts images into classes, such as kinds of label
     - ``collectra.ImageClassifierYOLO``
   * - ``collectra_yolo.ImageSegmenterYOLO``
     - Outlines each object of a kind, such as each specimen
     - ``collectra.ImageSegmenterYOLO``, ``collectra.ImageSegmentationYOLO``

In a pipeline file, give the task's type as its new name:

.. code-block:: yaml

    detect_labels:
      type: collectra_yolo.ObjectDetectorYOLO
      model: models/labels.pt
      input: image
      output: [label]

A pipeline file that gives a former name, such as ``collectra.ObjectDetectorYOLO``,
runs the same once collectra_yolo is installed. Without collectra_yolo, Collectra
cannot run a pipeline that uses these tasks, and says how to install it.

Install both packages together:

.. code-block:: bash

    pip install "collectra[ml] @ git+https://github.com/unimelbmdap/collectra.git" \
        "collectra_yolo @ git+https://github.com/unimelbmdap/collectra_yolo.git"

The `collectra_yolo documentation <https://unimelbmdap.github.io/collectra_yolo>`_
describes the settings and commands of each task.
