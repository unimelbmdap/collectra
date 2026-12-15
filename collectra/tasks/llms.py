"""Large Language Model (LLM) tasks for Collectra workflows, built on pydantic-ai.

A task fills its prompt template with the texts and images it is given and
asks a model for the answer: free text for one output node, or one field per
node when there are several. It can call lookups (pipeline resources such as
``EntityLookup``) before it answers.

The model is named as ``provider:model`` (``anthropic:claude-sonnet-5-5``,
``openai:gpt-5``, ``ollama:qwen2.5vl:7b``...). A bare name such as
``claude-sonnet-5-5`` still works for the main hosted providers.

With ``batch`` (or a run's ``--batch``), the prompts go through the provider's
batch API (Anthropic, OpenAI, Gemini), at about half the price.

Classes:
    LLMTask: What every task that asks a language model shares
    LLM: Ask a language model to read images or texts and give one or more fields
    LLMClassifier: Ask a language model which class an image or text belongs to
"""

__all__ = ["LLMTask", "LLM", "LLMClassifier", "model_id"]

import asyncio
import hashlib
import json
import os
import re
import threading
from dataclasses import dataclass
from datetime import timedelta
from functools import cached_property
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

import yaml
from cappa import Arg
from dotenv import load_dotenv
from pydantic import BaseModel, Field, create_model, field_validator, model_validator

from collectra.cli import command
from collectra.tasks.base import Many, Task
from collectra.tasks.metadata import Requirement, TaskCategory
from collectra.tasks.text_output import TextOutputTask
from collectra.types.base import Artefact
from collectra.types.images import Image
from collectra.types.links import Link
from collectra.types.texts import Text

from ..logger import get_logger

# pydantic-ai prints a banner the first time an agent runs; keep output clean.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

load_dotenv()

logger = get_logger(__name__)

# Added to the preamble of a task with answer_from.
ANSWER_FROM_INSTRUCTION = (
    "Answer with only the id of the matching entry in {lookup}, or with an empty "
    'string ("") if no entry is clearly the same. Do not guess.'
)

# Answers that mean "no match" to a task with answer_from (lower case).
NO_ANSWER = {"", "none", "n/a", "na", "null", "-", "no match", "unknown"}

DEFAULT_SYSTEM = "You are a helpful assistant."
DEFAULT_DELIMITER = "\n---\n"  # between the items of a many input
# How often the model may be asked to correct an answer that does not fit.
RETRIES = 3
# With the batch API: files gathered for one batch, how long a request waits
# for others to join its batch, and how soon a submitted batch is first checked.
BATCH_API_FILES = 1000
BATCH_MAX_WAIT = timedelta(seconds=10)
BATCH_POLL_INTERVAL = timedelta(seconds=30)

# Bare model names that still work, by the provider that serves them.
PROVIDERS = (
    (("claude",), "anthropic"),
    (("gpt", "o1", "o3", "o4", "chatgpt"), "openai"),
    (("gemini", "gemma"), "google"),
    (
        (
            "mistral",
            "pixtral",
            "codestral",
            "ministral",
            "magistral",
            "devstral",
            "open-mistral",
        ),
        "mistral",
    ),
    (("grok",), "xai"),
)


class LLMSetupError(RuntimeError):
    """The task cannot run as configured; raised, not logged page by page."""


class StructuredOutputUnsupported(LLMSetupError):
    """The model cannot produce structured output (it has no tool calling)."""


class ToolCallingUnsupported(LLMSetupError):
    """The model cannot call tools, which a task with ``tools`` needs."""


class BatchAPIUnsupported(LLMSetupError):
    """The model has no batch API, which a task with ``batch`` needs."""


def model_id(model: str) -> str:
    """``model`` as ``provider:model``, adding the provider to a bare name."""
    if ":" in model:
        return model
    for prefixes, provider in PROVIDERS:
        if model.startswith(prefixes):
            return f"{provider}:{model}"
    raise LLMSetupError(
        f"Cannot tell which provider serves model {model!r}. Give it as "
        "provider:model, for example anthropic:claude-sonnet-5-5, openai:gpt-5, "
        "or ollama:qwen2.5vl:7b for a local model."
    )


def _as_text(cls, value):
    """A field the model left out or filled with a non-string is still a string."""
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


# Every model call runs on one background event loop, whichever thread asks:
# pydantic-ai's HTTP clients are shared, and must stay on the loop they began on.
_loop: asyncio.AbstractEventLoop | None = None
_loop_lock = threading.Lock()


def _submit(coroutine):
    """Start ``coroutine`` on the shared event loop; return its future."""
    global _loop
    with _loop_lock:
        if _loop is None:
            _loop = asyncio.new_event_loop()
            threading.Thread(
                target=_loop.run_forever, name="collectra-llm", daemon=True
            ).start()
    return asyncio.run_coroutine_threadsafe(coroutine, _loop)


def _run(coroutine):
    """Run ``coroutine`` on the shared event loop and wait for its result."""
    return _submit(coroutine).result()


@dataclass
class _Lookups:
    """The lookups made in one conversation, to hold them to ``max_tool_calls``."""

    made: int = 0


def _limited_lookups(task: "LLMTask", tools: list):
    """The task's lookups as tools, refused past the limit and never raising."""
    from pydantic_ai import ModelRetry
    from pydantic_ai.toolsets import FunctionToolset, WrapperToolset

    class LimitedLookups(WrapperToolset):
        async def call_tool(self, name, tool_args, ctx, tool):
            lookups: _Lookups = ctx.deps
            if lookups.made >= task.max_tool_calls:
                return (
                    f"Lookup limit reached ({task.max_tool_calls}). "
                    "Give your final answer now, without further lookups."
                )
            lookups.made += 1
            logger.info("Task '%s' called %s(%s)", task.name, name, tool_args)
            try:
                return str(await super().call_tool(name, tool_args, ctx, tool))
            except ModelRetry:
                raise
            except Exception as error:
                return f"Lookup failed: {error}"

    return LimitedLookups(FunctionToolset(tools))


class LLMTask(Task):
    """What every task that asks a language model shares.

    The model, the prompt (``template``, with ``preamble`` and ``system``)
    filled with the task's inputs, lookups as ``tools``, prompt caching, the
    provider's batch API, asking many prompts at once, and recording what each
    page cost. A subclass says what form the answer takes (``_output_type``)
    and what the answer makes (``run``).
    """

    accepts_many = True
    # Other names a pipeline file may give a setting.
    SETTING_ALIASES: ClassVar[dict[str, str]] = {"prompt": "template"}
    requires = (
        Requirement.install("collectra[ml]"),
        Requirement.api_key(
            "from the model's provider (such as Anthropic, OpenAI or Google); "
            "none for a local model run with Ollama"
        ),
        Requirement.costs_money(
            "the provider charges for each page; a local model is free"
        ),
    )

    model: str = Field(
        description="The language model, as provider:model (such as "
        "anthropic:claude-sonnet-5-5), or a hosted model's name alone (such as "
        "claude-sonnet-5-5). A local model run with Ollama is ollama:<name>."
    )
    template: str = Field(
        default="",
        description="The prompt: what to read and how to give each field. Each "
        "{input} in it is replaced by that input, a text or an image. prompt is "
        "accepted as another name for it.",
    )
    preamble: str = Field(
        default="",
        description="Text put before the template, such as rules shared by "
        "several tasks.",
    )
    system: str = Field(
        default=DEFAULT_SYSTEM,
        description="The system prompt: who the model is to be, such as an "
        "expert in the collection. Empty uses a plain default.",
    )
    temperature: float | None = Field(
        default=None,
        description="How much the answers vary, from 0 (the same each time) "
        "up. Empty uses the model's own default; some models reject it.",
    )
    max_tokens: int | None = Field(
        default=None,
        description="The longest answer the model may give, in tokens. Empty "
        "uses the model's own limit.",
    )
    cache: bool = Field(
        default=True,
        description="Use the provider's prompt caching: the fixed text before "
        "the first image is then charged in full only once, not for each page.",
    )
    batch: bool = Field(
        default=False,
        description="Send the prompts through the provider's batch API, at "
        "about half the price; results can take up to a day. Files are gathered "
        "BATCH_API_FILES at a time (or batch_size, if larger) and sent as one "
        "batch. --batch turns this on for one run.",
    )
    tools: list[str] = Field(
        default_factory=list,
        description="Names of the pipeline's lookups (such as an EntityLookup) "
        "the model may search before answering. Needs a model that can call "
        "tools.",
    )
    max_tool_calls: int = Field(
        default=5,
        description="The most lookups the model may make for one prompt.",
    )
    delimiter: str = Field(
        default=DEFAULT_DELIMITER,
        description="What goes between the artefacts of an input written "
        "name+, which all go in its one placeholder: texts are joined with it, "
        "and it is put between images.",
    )

    def __init__(self, name: str, model: str, **kwargs):
        super().__init__(name, model=model, **kwargs)
        self._prefetched: dict[str, list] = {}
        # The system prompt, then (once a prompt is built) the user's content.
        self.messages: list = [self.system]

    @model_validator(mode="before")
    @classmethod
    def _prompt_is_another_name_for_template(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "prompt" not in data:
            return data
        data = dict(data)
        prompt = data.pop("prompt")
        if data.get("template") and prompt:
            raise ValueError(
                f"LLM task {data.get('name')!r} sets both template and prompt; "
                "use only one"
            )
        data["template"] = data.get("template") or prompt or ""
        return data

    @field_validator("system", mode="before")
    @classmethod
    def _empty_system_is_the_default(cls, value: Any) -> Any:
        return value or DEFAULT_SYSTEM

    @field_validator("tools", mode="before")
    @classmethod
    def _one_tool_or_several(cls, value: Any) -> Any:
        if value is None:
            return []
        return [value] if isinstance(value, str) else [str(tool) for tool in value]

    @model_validator(mode="after")
    def _settings_fit_together(self) -> "LLMTask":
        if len(self.output_names) != len(set(self.output_names)):
            raise ValueError(
                f"LLM task {self.name!r} lists the same output more than once"
            )
        if self.max_tool_calls < 1:
            raise ValueError(f"LLM task {self.name!r} needs max_tool_calls >= 1")
        return self

    @cached_property
    def llm(self):
        """The pydantic-ai model, loaded when it is first needed."""
        try:
            from pydantic_ai.models import infer_model
        except ModuleNotFoundError as error:
            if error.name != "pydantic_ai":
                raise
            raise ImportError(
                'LLM execution requires optional dependencies. Install with: pip install "collectra[ml]"'
            ) from error
        return infer_model(model_id(self.model))

    @property
    def output_names(self) -> list[str]:
        """The output node names, whether given as one name or a list."""
        output = getattr(self, "output", None)
        if output is None:
            return []
        return [output] if isinstance(output, str) else list(output)

    def model_settings(self) -> dict[str, Any]:
        """The settings sent with every request: only those that were set."""
        settings: dict[str, Any] = {}
        if self.temperature is not None:
            settings["temperature"] = self.temperature
        if self.max_tokens is not None:
            settings["max_tokens"] = self.max_tokens
        settings["cache"] = self.cache
        return settings

    @cached_property
    def agent(self):
        """The pydantic-ai agent that asks the model, with the task's tools."""
        from pydantic_ai import Agent

        model = self.llm
        supports_tools = model.profile.get("supports_tools", True)
        if self.tools and not supports_tools:
            raise ToolCallingUnsupported(
                f"LLM task {self.name!r} uses tools, but model {self.model!r} "
                "does not support tool calling. Use a model that does, or remove "
                "the tools."
            )
        toolsets = []
        if self.tools:
            toolsets.append(_limited_lookups(self, list(self._tool_objects().values())))
        return Agent(
            model,
            output_type=self._output_type(supports_tools),
            instructions=self.instructions(),
            toolsets=toolsets,
            deps_type=_Lookups,
            model_settings=self.model_settings(),
            retries=RETRIES,
            # An answer ends the conversation, even with lookups in the same reply.
            end_strategy="early",
        )

    @property
    def use_batch_api(self) -> bool:
        """Whether prompts go through the batch API: the task or the run asked."""
        return self.batch or self.context.batch_api

    def files_per_batch(self, batch_api: bool = False) -> int:
        """With the batch API, a large share of the run's files go in one batch."""
        if self.batch or batch_api:
            return max(self.batch_size, BATCH_API_FILES)
        return self.batch_size

    @command(name="run")
    def cli_run(
        self,
        inputs: list[str],
        output: Path | None = None,
        verbose: bool = False,
        usage: bool = False,
        render: bool = False,
        force: Annotated[
            bool,
            Arg(
                help="Rerun tasks whose outputs already exist, replacing those outputs. By default such tasks are skipped."
            ),
        ] = False,
        batch_size: Annotated[
            int | None,
            Arg(
                help="Prompts to send to the model at once. Omit to keep the task's own setting."
            ),
        ] = None,
        batch: Annotated[
            bool,
            Arg(
                help="Send the prompts through the provider's batch API: about half the price, but results can take up to a day."
            ),
        ] = False,
    ) -> None:
        """Run this task for the supplied input files."""
        self._run_from_cli(
            inputs,
            batch_size=batch_size,
            output=output,
            verbose=verbose,
            usage=usage,
            render=render,
            force=force,
            batch=batch,
        )

    def _check_batch_api(self) -> None:
        """Refuse to run at full price when batch prices were asked for."""
        if self.llm.batch_max_requests is None:
            raise BatchAPIUnsupported(
                f"LLM task {self.name!r} is set to use the batch API, but model "
                f"{self.model!r} does not have one. Batch APIs are offered for "
                "anthropic:, openai: and google: models. Use one of those, or run "
                "without batch."
            )

    def _batching(self):
        """The capability that sends the task's model requests in batches."""
        from pydantic_ai.capabilities import BatchModelRequests

        return BatchModelRequests(
            max_requests=self.llm.batch_max_requests,
            max_wait=BATCH_MAX_WAIT,
            poll_interval=BATCH_POLL_INTERVAL,
        )

    def validate_resources(self, resources: dict[str, Any]) -> None:
        """Fail early, when the pipeline connects, if a named tool does not exist."""
        for tool in self.tools:
            if tool not in resources:
                raise ValueError(
                    f"Task {self.name!r} uses unknown tool {tool!r}. "
                    f"Available tools: {', '.join(sorted(resources)) or 'none'}"
                )

    def _tool_objects(self) -> dict[str, Any]:
        """The task's tools by name, taken from the pipeline's resources."""
        if self.pipeline is None:
            raise LLMSetupError(
                f"LLM task {self.name!r} uses tools but is not part of a pipeline"
            )
        tools = [self.pipeline.resource(name).as_tool() for name in self.tools]
        return {tool.name: tool for tool in tools}

    # --- the prompt ---------------------------------------------------------------

    def get_pattern_matches(self) -> tuple:
        prompt = f"{self.preamble}\n\n{self.template}".strip()
        if not prompt:
            raise ValueError(
                f"LLM task {self.name!r} has no prompt; set template: (or prompt:) "
                "in its pipeline.yaml entry"
            )
        pattern = r"\{(.*?)\}"
        return prompt, pattern

    def image_content(self, image: Image) -> dict:
        """The image as a content block, in a format models accept."""
        return {"type": "image", "data": image.load(), "mime_type": image.mime()}

    def _add_content(self, value: Image | Text) -> dict:
        if isinstance(value, Image):
            return self.image_content(value)
        return self._add_text(value())

    def _add_many(self, values: Many) -> list[dict]:
        """The blocks for a many input: its items in order with the delimiter
        between them, texts and delimiters next to each other joined into one
        block. An empty input gives one empty text block."""
        pieces: list[str | Image] = []
        for index, value in enumerate(values):
            if index:
                pieces.append(self.delimiter)
            pieces.append(value if isinstance(value, Image) else str(value()).strip())
        blocks: list[dict] = []
        text = ""
        for piece in pieces:
            if isinstance(piece, Image):
                if text:
                    blocks.append(self._add_text(text))
                    text = ""
                blocks.append(self.image_content(piece))
            else:
                text += piece
        if text or not blocks:
            blocks.append(self._add_text(text))
        return blocks

    def _add_text(self, text: str) -> dict:
        text = (
            "''" if len(text.strip()) == 0 else text.strip()
        )  # Avoid empty string issues in some LLMs
        return {"type": "text", "text": text}

    def pre_run(self) -> tuple:
        self.messages = self.messages[:1]  # Reset to the system prompt
        prompt, pattern = self.get_pattern_matches()
        return prompt, pattern

    def check_inputs(self, *args: Text | Image) -> None:
        """Validate that the messages are not longer than the expected number of inputs."""
        residual_inputs = len(args)
        if len(self.messages) != 2:
            raise ValueError("Expected one system message and one human message.")
        for content in self.messages[1]:
            if isinstance(content, dict) and (
                content.get("type") == "image" or content.get("type") == "text"
            ):
                residual_inputs -= 1
        if residual_inputs > 0:
            raise ValueError("Number of inputs does not match the expected count")

    def replace_inputs(
        self, pattern: str, prompt: str, *args: Text | Image, **kwargs
    ) -> list[str | dict]:
        messages: list[str | dict] = list()
        while re.search(pattern, prompt):
            match = next(re.finditer(pattern, prompt))
            start, end = match.span()
            item = match[1].strip()
            replaced = False
            if prompt[:start]:
                messages.append(self._add_text(prompt[:start]))
            for arg in args:
                key = arg.name
                if key == item:
                    if isinstance(arg, Many):
                        messages.extend(self._add_many(arg))
                    else:
                        messages.append(self._add_content(arg))
                    replaced = True
                    break
            if item == "entities" and kwargs.get("entities", None):
                replaced = True
                messages.append(self._add_text(kwargs["entities"]))
            if not replaced:
                messages.append(
                    self._add_text(f"No content provided for {item}. Ignore this part.")
                )
            prompt = prompt[end:].strip()

        if prompt:
            messages.append(self._add_text(prompt))

        return messages

    def _build_messages(self, args: tuple) -> list[str | dict]:
        """Fill the prompt template for ``args``, leaving ``self.messages`` ready to send."""
        prompt, pattern = self.pre_run()
        content = self.replace_inputs(pattern, prompt, *args)
        self.messages.append(content)
        self.check_inputs(*args)
        return content

    def _user_content(self, content: list[dict]) -> list:
        """The prompt's blocks as pydantic-ai content, in the same order.

        With caching on, a cache point goes just before the first image, so the
        fixed text of the template ahead of it is reused from page to page.
        """
        from pydantic_ai.messages import BinaryContent, CachePoint

        parts: list = []
        for block in content:
            if block.get("type") == "image":
                if self.cache and parts and all(isinstance(p, str) for p in parts):
                    parts.append(CachePoint())
                parts.append(
                    BinaryContent(data=block["data"], media_type=block["mime_type"])
                )
            else:
                parts.append(block["text"])
        return parts

    @staticmethod
    def _cache_key(content: list[str | dict]) -> str:
        """Identify a prompt by its content (images are hashed, not stored)."""

        def digest(value: bytes) -> str:  # only an image's bytes need this
            return hashlib.sha256(value).hexdigest()

        return hashlib.sha256(
            json.dumps(content, sort_keys=True, default=digest).encode()
        ).hexdigest()

    # --- asking the model -------------------------------------------------------------

    async def _ask(self, content: list[dict], capabilities: list | None = None):
        """One conversation with the model for ``content``; its run result.

        ``capabilities`` are added to the run, such as batching its requests.
        """
        from pydantic_ai import UsageLimits
        from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded

        lookups = _Lookups()
        # Room for every allowed lookup, then a few turns to give the answer.
        limits = UsageLimits(request_limit=self.max_tool_calls + 3)
        try:
            return await self.agent.run(
                self._user_content(content),
                deps=lookups,
                usage_limits=limits,
                capabilities=capabilities,
            )
        except UsageLimitExceeded as error:
            raise RuntimeError(
                f"LLM task {self.name!r}: the model did not give a final answer "
                f"after {lookups.made} lookups"
            ) from error
        except UnexpectedModelBehavior as error:
            raise RuntimeError(
                f"LLM task {self.name!r}: the model did not give a final answer "
                f"({error})"
            ) from error

    async def _ask_all(self, contents: list[list[dict]]) -> list:
        """Ask for every prompt, ``batch_size`` at a time; failures are returned.

        With the batch API every prompt is asked at once: started together, the
        requests share one batch, and its responses come back at batch prices.
        """
        if self.use_batch_api:
            async with self._batching() as batching:
                return await asyncio.gather(
                    *(self._ask(c, capabilities=[batching]) for c in contents),
                    return_exceptions=True,
                )
        slots = asyncio.Semaphore(self.batch_size)

        async def one(content):
            async with slots:
                return await self._ask(content)

        return await asyncio.gather(*(one(c) for c in contents), return_exceptions=True)

    def prefetch(self, entries: list[list]) -> None:
        """Send the prompts for many entries to the model, ``batch_size`` at a time.

        Results are cached by prompt content and consumed by ``run``, so usage
        is recorded against the file that is actually being processed. A prompt
        that fails here is simply left for ``run`` to retry on its own.
        """
        self._prefetched = {}
        prompts: list[tuple[str, list]] = []
        for entry in entries:
            if not entry:
                continue
            try:
                content = self._build_messages(tuple(entry))
            except Exception as e:
                logger.warning(
                    "LLM task '%s' could not prepare an entry: %s", self.name, e
                )
                continue
            prompts.append((self._cache_key(content), content))
        if not prompts:
            return
        self.agent  # a setup problem is raised now, not logged for every prompt
        if self.use_batch_api:
            self._check_batch_api()
        results = _run(self._ask_all([content for _, content in prompts]))
        for (key, _), result in zip(prompts, results):
            if isinstance(result, Exception):
                logger.warning(
                    "LLM task '%s' prompt failed, will retry alone: %s",
                    self.name,
                    result,
                )
                continue
            self._prefetched.setdefault(key, []).append(result)

    def clear_prefetch(self) -> None:
        self._prefetched = {}

    def _record_usage(self, usage) -> None:
        """Add one conversation's usage to the run's ledger and the usage file.

        ``input_tokens`` includes the tokens read from and written to the cache.
        """
        if self.context.usage_ledger is not None:
            self.context.usage_ledger.add(self.name, self.model, usage)
        if not self.context.usage_file:
            return
        usage_file = self.context.usage_file
        data = {
            f"{self.name}": {
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "total_tokens": usage.input_tokens + usage.output_tokens,
                "cache_read_tokens": usage.cache_read_tokens,
                "cache_write_tokens": usage.cache_write_tokens,
                "requests": usage.requests,
            }
        }
        # In US dollars; left out when the model's prices are not known.
        if usage.cost is not None:
            data[self.name]["cost_usd"] = float(usage.cost)
        old_data = {}
        if usage_file.exists():
            with open(usage_file, "r") as f:
                old_data = yaml.safe_load(f) or dict()
        for key, value in old_data.items():
            if key not in data:
                data[key] = value
            else:
                for item, item_value in value.items():
                    data[key][item] = data.get(key, {}).get(item, 0) + item_value
        if "cost_usd" in data[self.name]:
            data[self.name]["cost_usd"] = round(data[self.name]["cost_usd"], 6)
        usage_file.parent.mkdir(parents=True, exist_ok=True)
        with open(usage_file, "w") as f:
            yaml.dump(data, f)

    def instructions(self) -> str:
        """What the model is told before every prompt: the system prompt."""
        return self.system

    def _output_type(self, supports_tools: bool):
        """The form of the answer the agent asks for, given whether the model
        can call tools (and so fill a form)."""
        raise NotImplementedError

    def _answer(self, response=None):
        """The model's run result for the prompt in ``self.messages``, asked for
        now unless ``response`` is already in hand; its usage is recorded."""
        if response is None:
            self.agent  # a setup problem is raised here, in the caller's thread
            if self.use_batch_api:
                # Not prefetched, or failed in its batch: asked again live.
                self._check_batch_api()
            response = _run(self._ask(self.messages[1]))
        self._record_usage(response.usage)
        return response

    def _reply(self, args: tuple):
        """Fill the template with ``args``; the model's run result for it, the
        prefetched one when there is one."""
        content = self._build_messages(args)
        cached = self._prefetched.get(self._cache_key(content))
        return self._answer(cached.pop(0) if cached else None)


class LLM(LLMTask, TextOutputTask):
    """Ask a language model to read images or texts and give one or more fields.

    The prompt (``template``, with ``preamble`` and ``system``) says what to
    read and how to write each field; ``{input}`` placeholders in it are filled
    with the task's inputs, images included. With one output the answer is that
    output's text; with several, the model gives one field per output, named
    after it. A language model can also tidy or match values, given lookups
    as ``tools``, and pick a catalogue record with ``answer_from``.

    With several outputs the model answers in structured form, one string
    field per output, and every output gets a Text (empty when the model found
    nothing); the template is where each field is described. With ``tools``
    and several outputs, the answer is given by calling one more tool, whose
    fields are the outputs. With ``answer_from``, an answer that is not one of
    the lookup's ids (such as ``none`` or a name) is saved as an empty text,
    and the preamble gets a line asking for only the id.
    """

    category = TaskCategory.EXTRACT_FIELDS
    example = """\
label_reader:
  type: collectra.LLM
  model: claude-sonnet-5-5
  input: label
  output:
  - collector
  - date
  template: |
    Read this specimen label. Give the collector's name and the date of
    collection exactly as written, or leave a field empty if it is not there.

    {label}
"""

    answer_from: str | None = Field(
        default=None,
        description="The name of a lookup with an id_column. The answer is then "
        'one of its ids (such as a catalogue IRN; "IRN 18903" is read as '
        "18903), or empty when nothing clearly matches. The lookup is added to "
        "tools. Only for a task with one output.",
    )

    def __init__(self, name: str, model: str, **kwargs):
        super().__init__(name, model, **kwargs)
        if self.answer_from is not None:
            if self.answer_from not in self.tools:
                self.tools.append(self.answer_from)
            rule = ANSWER_FROM_INSTRUCTION.format(lookup=self.answer_from)
            self.preamble = f"{self.preamble}\n\n{rule}" if self.preamble else rule

    @model_validator(mode="after")
    def _answer_from_needs_one_output(self) -> "LLM":
        if self.answer_from is not None and self.is_structured:
            raise ValueError(
                f"LLM task {self.name!r}: answer_from is for a task with one output"
            )
        return self

    @property
    def is_structured(self) -> bool:
        """Several output nodes mean the model must answer field by field."""
        return len(self.output_names) > 1

    @cached_property
    def output_model(self) -> type[BaseModel]:
        """One optional string field per output node, named after the node.

        Fields are positional (``field_0``...) with the node name as alias, so
        any node name works, even ones pydantic would reject as an attribute.
        """
        fields = {
            f"field_{index}": (str, Field(default="", alias=name))
            for index, name in enumerate(self.output_names)
        }
        return create_model(
            "LLMOutputs",
            __doc__=(
                "Fill in every field from the input. Leave a field as an empty "
                "string when the input does not contain it."
            ),
            __validators__={"as_text": field_validator("*", mode="before")(_as_text)},
            **fields,
        )

    def _output_type(self, supports_tools: bool):
        # With several outputs the answer itself is a tool call: the model is
        # free to look things up first and submits when it is done. With one,
        # the answer is the reply's text, and an empty reply (allowed by None)
        # means "nothing here" rather than a reply to ask for again.
        from pydantic_ai import ToolOutput

        if not self.is_structured:
            return str | None
        if not supports_tools:
            raise StructuredOutputUnsupported(
                f"LLM task {self.name!r} has {len(self.output_names)} outputs, which "
                f"needs structured output, but model {self.model!r} does not support "
                "tool calling. Use a model that does, or give the task one output."
            )
        return ToolOutput(self.output_model, name=self.output_model.__name__)

    def validate_resources(self, resources: dict[str, Any]) -> None:
        super().validate_resources(resources)
        if self.answer_from is not None and not getattr(
            resources[self.answer_from], "ids", None
        ):
            raise ValueError(
                f"Task {self.name!r} takes its answer_from {self.answer_from!r}, "
                "which has no ids: give that lookup a table and its id_column"
            )

    def _answer_id(self, answer: str) -> str:
        """The answer as one of the ``answer_from`` lookup's ids, or ""."""
        lookup = self.pipeline.resource(self.answer_from)
        value = answer.strip().strip("\"'").strip().rstrip(".").strip()
        if lookup.id_column:
            prefix = re.match(
                rf"{re.escape(lookup.id_column)}\s*[:#]?\s*", value, re.IGNORECASE
            )
            value = value[prefix.end() :] if prefix else value
        if value in set(lookup.ids):
            return value
        if value.lower() not in NO_ANSWER:
            logger.warning(
                "Task '%s' answered %r, which is not an id in '%s': saved as empty",
                self.name,
                answer,
                self.answer_from,
            )
        return ""

    def _fields(self, parsed: BaseModel) -> dict[str, str]:
        """The structured answer as ``{node name: text}``, in output order."""
        values = {}
        for index, name in enumerate(self.output_names):
            value = getattr(parsed, f"field_{index}")
            values[name] = "" if value in ('""', "''") else value.strip()
        return values

    def invoke(self, response=None) -> str | dict[str, str]:
        """Ask the model (unless ``response`` is already in hand) and read the reply.

        Returns text for a single output, or ``{node name: text}`` for several.
        """
        response = self._answer(response)
        if self.is_structured:
            return self._fields(response.output)
        output = response.output or ""
        output = "" if output in ('""', "''") else output.strip()
        return self._answer_id(output) if self.answer_from else output

    def run(self, *args: Text | Image) -> Text | list[Text] | None:
        """Fill the template with ``args``, ask the model and return its answer.

        A failed call or an unreadable reply raises: the pipeline then records
        the failure and saves no output, so the next run tries again. Returning
        nothing would be saved as "found nothing" and never retried.
        """
        content = self._build_messages(args)

        cached = self._prefetched.get(self._cache_key(content))
        response = self.invoke(cached.pop(0) if cached else None)

        if self.is_structured:
            return [
                self.text_output(value, name=node) for node, value in response.items()
            ]
        return self.text_output(response)


class LLMClassifier(LLMTask):
    """Ask a language model which class an image or text belongs to.

    Like an image classifier, each output is a class, and the task links the
    class it picks to its input; but no model is trained: a language model
    looks at the input and picks a class, told what each class is in
    ``classes``. It answers through a form whose only choices are the classes,
    so it cannot give anything else, with a short reason that is kept with
    the link (unless ``reason`` is off).

    The first input given on its own (not as ``name+``) is what the class is
    linked to, usually an image or crop; any others are context, such as the
    title of the artwork. Without a ``template``, the prompt shows the inputs
    in order and asks for the class.
    """

    category = TaskCategory.CLASSIFY
    example = """\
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
"""

    classes: dict[str, str] = Field(
        default_factory=dict,
        description="What each class (output) is, as output: description. The "
        "model is told these to choose between them; a class left out is "
        "described by its name alone.",
    )
    reason: bool = Field(
        default=True,
        description="Ask the model for a short reason for its choice, kept "
        "with the link as reason.",
    )

    @model_validator(mode="before")
    @classmethod
    def _a_prompt_from_the_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict) or data.get("template") or data.get("prompt"):
            return data
        names = data.get("input") or []
        names = [names] if isinstance(names, str) else list(names)
        names = [re.sub(r"\+$", "", str(name)) for name in names]
        if not names:
            return data
        parts = [f"Classify this {names[0].replace('_', ' ')}.\n\n{{{names[0]}}}"]
        for name in names[1:]:
            parts.append(f"Its {name.replace('_', ' ')}, for context:\n{{{name}}}")
        return {**data, "template": "\n\n".join(parts)}

    @model_validator(mode="after")
    def _classes_fit_the_outputs(self) -> "LLMClassifier":
        if len(self.output_names) < 2:
            raise ValueError(
                f"LLM classifier {self.name!r} needs at least two outputs, one "
                "for each class"
            )
        for name in self.classes:
            if name not in self.output_names:
                raise ValueError(
                    f"LLM classifier {self.name!r} describes class {name!r}, but "
                    f"{name!r} is not one of its outputs: "
                    f"{', '.join(self.output_names)}"
                )
        return self

    @cached_property
    def output_model(self) -> type[BaseModel]:
        """The answer form: one of the classes, and a reason if asked for."""
        fields: dict[str, Any] = {
            "choice": (
                Literal[tuple(self.output_names)],
                Field(description="The class the input belongs to."),
            )
        }
        if self.reason:
            fields["reason"] = (
                str,
                Field(
                    default="",
                    description="One short sentence: what in the input decided "
                    "the class.",
                ),
            )
        return create_model(
            "Classification",
            __doc__="Give the one class the input belongs to.",
            **fields,
        )

    def instructions(self) -> str:
        """The system prompt, then the classes to choose between."""
        lines = [
            f"- {name}: {self.classes[name]}" if self.classes.get(name) else f"- {name}"
            for name in self.output_names
        ]
        return (
            f"{self.system.rstrip()}\n\nAnswer with exactly one of these classes:\n"
            + "\n".join(lines)
        )

    def _output_type(self, supports_tools: bool):
        from pydantic_ai import ToolOutput

        if not supports_tools:
            raise StructuredOutputUnsupported(
                f"LLM classifier {self.name!r} answers by filling a form, but "
                f"model {self.model!r} does not support tool calling. Use a model "
                "that does."
            )
        return ToolOutput(self.output_model, name=self.output_model.__name__)

    def _link_target(self, args: tuple) -> Artefact:
        """The first input given on its own: what the class is linked to."""
        for arg in args:
            if isinstance(arg, Artefact) and not isinstance(arg, Many):
                return arg
        raise ValueError(
            f"LLM classifier {self.name!r} needs an input to link its class to: "
            "give it one on its own, not as name+"
        )

    def run(self, *args: Image | Text) -> Link:
        """Ask the model which class the inputs belong to; link it to the first.

        A failed call raises, so nothing is saved and the next run tries again.
        """
        target = self._link_target(args)
        answer = self._reply(args).output
        extra = (
            {"reason": answer.reason.strip()} if getattr(answer, "reason", "") else {}
        )
        return Link(name=answer.choice, target=target, **extra)
