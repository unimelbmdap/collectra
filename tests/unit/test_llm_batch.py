"""Sending an LLM task's prompts through the provider's batch API, at batch prices."""

from datetime import timedelta
from unittest.mock import MagicMock

import pytest

from collectra.cli import invoke
from collectra.commons import TaskContext
from collectra.tasks import llms
from collectra.tasks.llms import BATCH_API_FILES, LLM, LLMSetupError
from collectra.types import Text
from tests.unit.scripted_llm import Scripted, prompt_text


@pytest.fixture(autouse=True)
def quick_batches(monkeypatch):
    """Real batches are checked on every 30 seconds; the test ones finish at once."""
    monkeypatch.setattr(llms, "BATCH_POLL_INTERVAL", timedelta(milliseconds=1))
    monkeypatch.setattr(llms, "BATCH_MAX_WAIT", timedelta(milliseconds=50))


def task_with(model, **kwargs):
    kwargs.setdefault("template", "{text}")
    task = LLM("describe", "fake-model", **kwargs)
    task.__dict__["llm"] = model  # bypasses loading the real model
    return task


def entries_for(*texts):
    return [[Text(name="text", data=text)] for text in texts]


def by_text(text):
    return f"answer to {text}"


# --- the option ---------------------------------------------------------------


def test_batch_is_off_unless_the_task_asks_for_it():
    assert task_with(Scripted()).batch is False
    assert task_with(Scripted(), batch=True).batch is True


def test_the_batch_api_is_used_when_the_task_or_the_run_asks_for_it():
    assert not task_with(Scripted()).use_batch_api
    assert task_with(Scripted(), batch=True).use_batch_api
    task = task_with(Scripted())
    task.context = TaskContext(batch_api=True)
    assert task.use_batch_api


def test_files_per_batch_is_the_batch_size_when_running_live():
    assert task_with(Scripted()).files_per_batch() == 1
    assert task_with(Scripted(), batch_size=4).files_per_batch() == 4


def test_files_per_batch_is_large_with_the_batch_api():
    assert task_with(Scripted(), batch=True).files_per_batch() == BATCH_API_FILES
    assert task_with(Scripted()).files_per_batch(batch_api=True) == BATCH_API_FILES
    larger = BATCH_API_FILES + 1
    assert task_with(Scripted(), batch=True, batch_size=larger).files_per_batch() == (
        larger
    )


def test_the_run_command_passes_batch_to_the_pipeline():
    task = task_with(Scripted())
    task.pipeline = MagicMock()
    invoke(task, ["run", "x.stg", "--batch"], name="task")
    invoke(task, ["run", "x.stg", "--batch-size", "4"], name="task")
    calls = [call.kwargs for call in task.pipeline.cli_run.call_args_list]
    assert [call["batch"] for call in calls] == [True, False]
    assert all(call["single"] and call["task"] == "describe" for call in calls)
    assert task.batch_size == 4


# --- prefetching through the batch API ------------------------------------------


def test_prefetch_sends_every_prompt_in_one_batch():
    model = Scripted(reply=by_text)
    task = task_with(model, batch=True)
    task.prefetch(entries_for("a", "b", "c"))
    assert model.batches == [3]
    assert sorted(prompt_text(r) for r in model.requests) == ["a", "b", "c"]


def test_batch_size_does_not_split_the_batch():
    model = Scripted(reply=by_text)
    task = task_with(model, batch=True, batch_size=2)
    task.prefetch(entries_for("a", "b", "c"))
    assert model.batches == [3]


def test_run_reuses_batched_answers_without_asking_again():
    model = Scripted(reply=by_text)
    task = task_with(model, batch=True)
    task.prefetch(entries_for("a", "b"))
    assert task.run(*entries_for("b")[0]).data == "answer to b"
    assert task.run(*entries_for("a")[0]).data == "answer to a"
    assert len(model.requests) == 2


def test_the_run_option_turns_batching_on():
    model = Scripted(reply=by_text)
    task = task_with(model, batch_size=2)
    task.context = TaskContext(batch_api=True)
    task.prefetch(entries_for("a", "b"))
    assert model.batches == [2]


def test_live_prefetch_makes_no_batches():
    model = Scripted(reply=by_text)
    task = task_with(model, batch_size=2)
    task.prefetch(entries_for("a", "b"))
    assert model.batches == []


def test_a_prompt_that_fails_in_the_batch_is_asked_again_live(caplog):
    failed = set()

    def reply(text):
        if text == "b" and text not in failed:
            failed.add(text)
            return RuntimeError("boom")
        return by_text(text)

    model = Scripted(reply=reply)
    task = task_with(model, batch=True)
    with caplog.at_level("WARNING", logger="collectra"):
        task.prefetch(entries_for("a", "b"))
    assert "will retry alone" in caplog.text
    assert task.run(*entries_for("b")[0]).data == "answer to b"
    assert model.batches == [2]  # the retry was live, not another batch


def test_structured_answers_come_back_from_a_batch():
    model = Scripted(reply=lambda text: {"genus": f"G {text}", "species": "s"})
    task = task_with(model, batch=True, output=["genus", "species"])
    task.prefetch(entries_for("a"))
    genus, species = task.run(*entries_for("a")[0])
    assert (genus.data, species.data) == ("G a", "s")
    assert model.batches == [1]


# --- models without a batch API -------------------------------------------------


def test_prefetch_refuses_a_model_without_a_batch_api():
    model = Scripted(reply=by_text, batch_api=False)
    task = task_with(model, batch=True)
    with pytest.raises(LLMSetupError, match="batch API"):
        task.prefetch(entries_for("a"))
    assert model.requests == []


def test_run_refuses_a_model_without_a_batch_api_rather_than_pay_full_price():
    model = Scripted(reply=by_text, batch_api=False)
    task = task_with(model, batch=True)
    with pytest.raises(LLMSetupError, match="fake-model"):
        task.run(*entries_for("a")[0])
    assert model.requests == []


def test_a_model_without_a_batch_api_still_runs_live():
    model = Scripted(reply=by_text, batch_api=False)
    assert task_with(model).run(*entries_for("a")[0]).data == "answer to a"
