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
     - Also known as
   * - ``collectra.ObjectDetectorYOLO``
     - Finds regions of an image, such as labels
     - ``collectra.ObjectDetectionYOLO``
   * - ``collectra.ImageClassifierYOLO``
     - Sorts images into classes, such as kinds of label
     -
   * - ``collectra.ImageSegmenterYOLO``
     - Outlines each object of a kind, such as each specimen
     - ``collectra.ImageSegmentationYOLO``

The tasks keep their names, so a pipeline file that uses them runs the same once
the package is installed. Without it, Collectra cannot run a pipeline that uses
them.

Install both packages together:

.. code-block:: bash

    pip install "collectra[ml] @ git+https://github.com/unimelbmdap/collectra.git" \
        "collectra_yolo @ git+https://github.com/unimelbmdap/collectra_yolo.git"

The `collectra_yolo documentation <https://unimelbmdap.github.io/collectra_yolo>`_
describes the settings and commands of each task.
