Entity Resolution
=================

These tasks consume ``Text`` and produce ``Text`` containing a resolved name or
identifier. Both find candidates in their reference data with BM25 search,
then ask a language model to choose among them, so they need the model's
provider credentials.

BM25 is run locally and costs nothing. It matches whole words and also each
word's three-letter pieces (trigrams), so a misspelt or misread name such as
``Monograptas`` still finds ``Monograptus``. Rarer words and pieces count for
more.

LLMCanonicaliser
----------------

Matches text against an entity file using BM25 retrieval and an LLM.
Configure ``model``, ``entities`` (a text file containing one entity per line),
and a ``template`` using the input name and ``{entities}`` for retrieved candidates.
``count`` sets how many of the best-matching entities are offered (default 5).
The file is indexed the first time the task needs it. ``entities`` may instead
be a comma-separated list, which is offered whole.

Commands: ``run`` only, with the :doc:`shared run options <index>`::

    collectra --pipeline pipeline.yaml task canonicalise run results/page001.collectra --usage
    collectra --pipeline pipeline.yaml task canonicalise run --help

Here ``canonicalise`` is the configured name of a
``collectra.LLMCanonicaliser`` task. There is no ``train`` command.

Settings
~~~~~~~~

.. collectra-task:: collectra.LLMCanonicaliser
   :no-description:

Finding an IRN
--------------

The ``IRNResolver`` task has been removed. To find the IRN of a taxon, party or
site, give an :doc:`LLM <llm>` task an ``EntityLookup`` that reads the reference
workbook, with ``answer_from`` naming it: see :ref:`llm-ids`.
