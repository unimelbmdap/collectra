LLM Classifier
==============

``collectra.LLMClassifier`` asks a language model which class an image or text
belongs to. It works like an :doc:`image classifier <image_classification>`:
each output is a class, and the task returns a :doc:`../artefacts/link` to its
input under the class it picks. No model is trained. Instead you describe each
class, and the model chooses between them. It suits checks that are easy to
describe but have too few examples to train on, such as whether a detector's
box really holds what it was looking for.

It shares everything with the :doc:`LLM task <llm>` except what it makes: the
same models and providers, ``template`` and ``system`` prompts, ``tools``,
prompt caching, ``batch_size``, the batch API, and the usage table and
``usage.yaml``. It needs ``collectra[ml]`` and a model that supports tool
calling.

.. code-block:: yaml

    hourglass_checker:
      type: collectra.LLMClassifier
      model: claude-sonnet-5-5
      input: hourglass
      output:
      - hourglass_confirmed
      - hourglass_false_positive
      classes:
        hourglass_confirmed: A sandglass or hourglass, of any style.
        hourglass_false_positive: Anything else, such as a clock, vase or lamp.

How it decides
--------------

- **The classes:** the model's instructions are the ``system`` prompt, followed
  by the classes it must choose between, each with its description from
  ``classes``. A class without a description is listed by its name alone. Each
  key of ``classes`` must be one of the outputs, and there must be at least
  two outputs.
- **The answer:** the model answers by filling a form whose only choices are
  the classes, so it can't reply in free text or invent a class. An answer
  outside the classes is sent back to it to correct.
- **The reason:** the form also asks for one short sentence on what decided
  the class. It's saved with the link as ``reason``, and shown with it in the
  results. Set ``reason: false`` to leave it out.

Inputs and the prompt
---------------------

The class is linked to the first input given on its own (not as ``name+``),
usually an image or crop. Any other inputs are context, such as an artwork's
title. Without a ``template``, the prompt is made from the inputs:

.. code-block:: text

    Classify this hourglass.

    {hourglass}

    Its title, for context:
    {title}

With a ``template``, as for the LLM task, each ``{input}`` in it is replaced by
that input.

What it saves
-------------

Each page gets one link, under the class the model chose, pointing to the
input. The other classes are saved empty:

.. code-block:: yaml

    hourglass_confirmed:
      type: collectra.Link
      id: hourglass_confirmed
      parents: hourglass
      reason: Two glass bulbs in a wooden frame, held by the figure of Time.
    hourglass_false_positive: []

A failed call saves nothing, so the next run asks again.

Settings
--------

.. collectra-task:: collectra.LLMClassifier
   :no-description:
