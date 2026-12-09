Evaluating an Object Detector
=============================

Every object detector (:doc:`YOLO <object_detection_yolo>`,
:doc:`RF-DETR <object_detection_rfdetr>`, :doc:`DETR <object_detection_detr>`
and :doc:`SAM 3 <object_detection_sam3>`) has an ``evaluate`` command. It runs
the detector on pages whose regions were marked by hand (*gold* pages) and
scores the boxes it finds against the marked ones. It reports mAP50, mAP50-95,
precision, recall and F1, for all classes and for each class.

The scores are worked out by Collectra in the same way for every backend, so
detectors of different kinds can be compared fairly.

.. code-block:: bash

    collectra --pipeline pipeline.yaml task label_detector evaluate gold
    collectra --pipeline pipeline.yaml task label_detector evaluate --help

An installed pipeline names its tasks directly, so with the ``grapto``
pipeline this is ``grapto label_detector evaluate gold``.

What it needs
-------------

The gold pages are results folders (ending in the pipeline's extension, such as
``.grapto``) holding:

* the task's input image (for example ``specimen_sheet``), which the detector
  is run on;
* the regions marked by hand, saved as the task's outputs (for example
  ``primary_label`` and ``extra_annotation``). Marked boxes can be drawn and
  corrected in the :doc:`GUI <../gui>`.

Pages that do not have the task's input are left out, with a warning naming
them, since there is nothing to run the detector on and every marked box would
count as missed. If none of the pages has the input, ``evaluate`` stops with an
error.

The gold boxes should be marked by a person, not made by the same model. Boxes
the model made itself, and that were only checked, flatter it.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Option
     - What it does
   * - ``INPUTS...``
     - Results folders, or folders holding them (only the folders directly
       inside are looked at), whose regions were marked by hand.
   * - ``--partition NAME``
     - Only the pages of this partition, such as ``test`` or ``validation``.
       Pages are put in partitions with the :doc:`partition command <../cli>`.
       Omit it to use every page. It is an error if no pages are in the
       partition.
   * - ``--threshold VALUE``
     - The confidence, from 0 to 1, a box needs to count for precision, recall,
       F1, ``--boxes`` and ``--confusion``. Omit it to use the task's own
       ``threshold`` (``--help`` shows its value). It does not change mAP; see
       below.
   * - ``--model PATH``
     - Evaluate this checkpoint instead of the task's ``model``, for example a
       newly trained one. A relative path is found from the pipeline's folder,
       as when running.
   * - ``--resolution PIXELS``
     - Run the detector at this image size. Omit it to use the task's
       ``resolution`` if the pipeline sets one, or else the size the model was
       trained at, as when running. SAM 3 always uses its own size.
   * - ``--output FILE.csv``
     - Save the table of metrics: an ``all`` row, then one row per class.
   * - ``--boxes FILE.csv``
     - Save every box, one per row, as a true positive, a false positive or a
       false negative. See `Every box`_.
   * - ``--confusion FILE.csv``
     - Show the confusion matrix and save it. See `The confusion matrix`_.

For example, to score a newly trained model on the test partition and keep
everything:

.. code-block:: bash

    grapto label_detector evaluate gold100 --partition test \
        --model label_detector-v3.pt \
        --output metrics.csv --boxes boxes.csv --confusion confusion.csv

What it reports
---------------

.. code-block:: text

    Grapto · label_detector on 99 pages
    ┏━━━━━━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━━┓
    ┃ Class            ┃ Boxes ┃ Found ┃ mAP50 ┃ mAP50-95 ┃     P ┃     R ┃    F1 ┃
    ┡━━━━━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━━┩
    │ all              │   142 │   145 │ 0.827 │    0.750 │ 0.862 │ 0.880 │ 0.871 │
    ├──────────────────┼───────┼───────┼───────┼──────────┼───────┼───────┼───────┤
    │ primary_label    │   103 │   104 │ 0.989 │    0.971 │ 0.962 │ 0.971 │ 0.966 │
    │ extra_annotation │    39 │    41 │ 0.665 │    0.529 │ 0.610 │ 0.641 │ 0.625 │
    └──────────────────┴───────┴───────┴───────┴──────────┴───────┴───────┴───────┘
    ✓ mAP50 0.827 · mAP50-95 0.750 · precision 0.862 · recall 0.880 at threshold 0.25

**Boxes**
    The number of boxes marked by hand.
**Found**
    The number of boxes the detector found, at the threshold.
**mAP50**
    Average precision, counting a box as found when it overlaps a marked box of
    the same class by at least half (IoU ≥ 0.5). For the ``all`` row it is the
    mean over the classes that have marked boxes.
**mAP50-95**
    The mean of the average precision at IoU 0.50, 0.55, … 0.95. It rewards
    boxes that fit closely, not only ones in the right place.
**P, R, F1**
    Precision (the share of boxes found that match a marked box), recall (the
    share of marked boxes found) and their harmonic mean. These use IoU 0.5 and
    count only the boxes at the threshold, as a real run would keep them.

Each marked box can be found by one box at most. A second box on the same
region is a false positive.

How it works
^^^^^^^^^^^^

While evaluating, the detector runs with a very low threshold (0.001), so that
average precision can see every box it could find, from the surest down. This
is why mAP does not depend on ``--threshold``. Precision, recall and F1 then
keep only the boxes at the threshold. The task's own threshold is put back
afterwards.

Average precision is read at COCO's 101 recall points. Boxes are compared in the
coordinates of the image file, so a detector that runs on a crop of a page is
scored where its boxes really are.

The numbers will differ a little from those Ultralytics prints when it
validates a YOLO model: it interpolates precision differently and chooses its
own confidence for precision and recall. Collectra's numbers follow COCO's
definitions and are the same for every backend.

Every box
---------

``--boxes`` saves what happened to each box, one per row. That makes it easy to
find the errors and look at them:

.. code-block:: text

    page,image,class,outcome,confused_with,confidence,iou,marked_id,x1,y1,x2,y2
    …/MMRIRN1613318_P352034.grapto,MMRIRN1613318_P352034.jpg,primary_label,false negative,extra_annotation,,0.0,primary_label-2,0.341,0.115,0.464,0.232

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Column
     - What it holds
   * - ``page``, ``image``
     - The page's folder and its image file.
   * - ``class``
     - The box's class.
   * - ``outcome``
     - ``true positive`` (a box found that matches a marked box), ``false
       positive`` (a box found where nothing of its class was marked) or
       ``false negative`` (a marked box the detector missed).
   * - ``confused_with``
     - The other class, when a box was found as the wrong one: for a false
       negative, the class the detector called it; for a false positive, the
       class of the marked box it lies on. Empty otherwise.
   * - ``confidence``
     - How sure the detector was (empty for a missed box).
   * - ``iou``
     - For a true positive, how well the box fits the marked one. Otherwise, how
       close the nearest box of the same class came, so near misses stand out.
   * - ``marked_id``
     - The id of the marked box, for a true positive or a false negative, to
       find it on its page.
   * - ``x1``, ``y1``, ``x2``, ``y2``
     - The box: the detector's for a true or false positive, the marked one for
       a false negative. Measured as fractions of the image's width and height.

There are no true negatives in object detection: the empty background is not
made of separate things, so it cannot be counted.

Some useful ways to read it:

* ``outcome`` is ``false negative`` with an ``iou`` of about 0.3 to 0.5: the
  detector found the region but drew the box loosely, or the marked box covers
  only part of something.
* A ``confused_with`` value: the box is right but the class is wrong (or the
  marking is).
* A false positive with a high ``confidence``: often something that should
  have been marked and was not.

The confusion matrix
--------------------

``--confusion`` shows which class each marked box was found as, and saves the
matrix:

.. code-block:: text

    Confusion matrix: marked (rows), found (columns)
    ┏━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┓
    ┃                  ┃ primary_label ┃ extra_annotation ┃ background ┃
    ┡━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━┩
    │ primary_label    │            99 │                2 │          2 │
    │ extra_annotation │             1 │               25 │         13 │
    │ background       │             4 │               14 │          0 │
    └──────────────────┴───────────────┴──────────────────┴────────────┘

Rows are the marked class and columns the class the detector found it as, so
the diagonal counts the boxes found as the right class. The ``background``
column counts marked boxes that were missed, and the ``background`` row counts
boxes found where nothing was marked.

Boxes are matched whatever their class, closest overlap first, at IoU 0.5 and
the threshold. That is how a primary label found as an extra annotation shows
up off the diagonal, rather than as one miss and one unrelated false positive.
The ``confused_with`` column of ``--boxes`` uses the same matching, so the two
always agree. The saved CSV has the same layout, with ``marked / found`` in its
first cell.

Looking at the errors in the chat
---------------------------------

The assistant (in the GUI's chat tab, or a pipeline's MCP server in Claude
Desktop) can read a ``--boxes`` file and open what it finds in the GUI. For
example:

* *Show me the primary labels the detector called extra annotations, from
  boxes.csv.*
* *Show me the extra annotations the detector missed.*
* *Which false positives was the detector most sure of?*

It uses two tools:

``filter_evaluation``
    Filters the boxes by outcome, class, ``confused_with``, page, and ranges of
    confidence and IoU. It also counts how many of each outcome each class has.
    A true positive or false negative can then be opened in the GUI with its
    marked box selected.
``view_evaluation_box``
    Shows one box drawn on its image: green for a true positive, red for a false
    positive and orange for a missed box. A false positive is not saved on the
    page, so this is how to see one.

An MCP server started with allowed folders can read an evaluation file only if
it is inside one of them.

From Python
-----------

``evaluate`` returns a ``DetectionReport``, and the functions behind it are in
``collectra.evaluator.detection``, for scoring boxes from anywhere:

.. code-block:: python

    from collectra import Pipeline

    pipeline = Pipeline.from_file("pipeline.yaml")
    pipeline.connect()
    task = pipeline.node_manager.resolve_node("label_detector").get_task()

    report = task.evaluate(["gold"], partition="test", boxes="boxes.csv")
    print(report.map50, report.map50_95)
    for metrics in report.classes:
        print(metrics.label, metrics.ap50, metrics.precision, metrics.recall)

``detection_metrics``, ``box_outcomes`` and ``confusion_matrix`` each take lists
of ``Box`` objects (gold and predicted) and a threshold.

This command scores a detector by running it. To compare boxes already saved in
two folders of results (the detector's and the gold), use ``evaluate`` on the
crop artefact instead; see :doc:`../artefacts/image_crop`.
