BarcodeReader
=============

``collectra.BarcodeReader`` finds and decodes barcodes in a whole image or an
``ImageCrop``. It runs locally on the CPU using ``zxing-cpp``, included with
Collectra. It needs no trained detector, GPU, model download or API key.

.. code-block:: yaml

    barcode_reader:
      type: collectra.BarcodeReader
      input: specimen_sheet
      output: barcode_value

Every decoded symbol produces one ``Text`` artefact. Values remain strings,
including letter prefixes and leading zeros; a barcode may also contain a URL
or other text. The reader searches all formats supported by its backend,
including linear barcodes and QR codes. No successful decode produces an empty
list, not a guessed identifier. Multiple symbols remain separate artefacts,
even when their payloads match.

The reader uses the full-resolution, oriented input. ``try_rotate`` defaults
to true to search for rotated symbols, and ``try_invert`` defaults to true to
also try light symbols on dark backgrounds. Skew, damage, blur and insufficient
resolution may still prevent decoding. A label crop can be used as the input
when scanning the whole sheet does not work; do not crop away the barcode's
surrounding blank margin.

Each text links to the input image or crop through ``parents`` and records:

* ``barcode_format``: the decoded symbol's format.
* ``barcode_rotation``: the backend's rotation in degrees.
* ``barcode_position``: four ``[x, y]`` pixel coordinates, in top-left,
  top-right, bottom-right, bottom-left order, relative to the oriented image
  passed to the decoder. For a crop these are crop-local, not sheet coordinates.

Reading a barcode does not establish whether its payload is a registration
number or another identifier. Give the decoded values to a later task that
interprets their role using the label context. Keep OCR or language-model
readings separate; a disagreement is evidence to review, not a reason to
silently alter the decoded value.

For example, an LLM consolidator can receive every decoded value on a page
with ``input: [barcode_value+, primary_label_text+]`` and corresponding
``{barcode_value}`` and ``{primary_label_text}`` placeholders in its template.
An empty barcode list does not prevent this consolidator from running.

Commands
--------

``run`` is the only task command, with the :doc:`shared run options <index>`.

.. code-block:: bash

    collectra --pipeline pipeline.yaml task barcode_reader run images

Settings
--------

.. collectra-task:: collectra.BarcodeReader
   :no-description:
