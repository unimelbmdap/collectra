"""Generic, recursive Cappa adapter for runtime Python objects."""

from __future__ import annotations

import inspect
from pathlib import Path
from dataclasses import field, fields, make_dataclass, replace
from typing import (
    Annotated,
    Any,
    Callable,
    Mapping,
    get_args,
    get_origin,
    get_type_hints,
)

import cappa
from cappa.help import (
    ArgGroup,
    HelpFormatter,
    add_short_args,
    format_arg_name,
    format_args,
)
from rich.console import Console, NewLine
from rich.markdown import Markdown
from rich.padding import Padding
from rich.table import Table
from rich.text import Text

CLI_KIND = "__collectra_cli_kind__"
CLI_NAME = "__collectra_cli_name__"
CLI_AVAILABLE = "__collectra_cli_available__"
CLI_TOP_LEVEL = "__collectra_cli_top_level__"
CLI_DEPRECATED = "__collectra_cli_deprecated__"
# Set on a command's schema class: the (order, heading) it is listed under in --help.
CLI_HEADING = "__collectra_cli_heading__"

# Mark an optional parameter as positional: ``Annotated[str | None, Positional]``.
# Other parameters with a default become ``--options``.
Positional = object()


def _member(
    kind: str,
    name: str | None = None,
    available: Callable[[], Any] | None = None,
    **extra: Any,
):
    def decorate(func: Callable[..., Any]) -> Callable[..., Any]:
        setattr(func, CLI_KIND, kind)
        setattr(func, CLI_NAME, name)
        setattr(func, CLI_AVAILABLE, available)
        for attribute, value in extra.items():
            setattr(func, attribute, value)
        return func

    return decorate


def command(
    func: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    available: Callable[[], Any] | None = None,
):
    """Mark a method as a terminal CLI command.

    ``available`` is checked each time the CLI is built; a command whose check
    is falsy (for example, one that needs an optional program) is left out.
    """
    decorator = _member("command", name, available)
    return decorator(func) if func is not None else decorator


def group(
    func: Callable[..., Mapping[str, Any]] | None = None,
    *,
    name: str | None = None,
    top_level: tuple[int, str] | None = None,
    deprecated: bool | str = False,
):
    """Mark a method as a mapping of named child CLI objects.

    With ``top_level=(order, heading)`` each child is also a command of the
    object itself, listed in --help under ``heading``; groups are listed in
    ``order`` after the object's own commands. ``deprecated`` marks the group
    command itself as deprecated, with an optional message for its users.
    """
    decorator = _member(
        "group",
        name,
        **{CLI_TOP_LEVEL: top_level, CLI_DEPRECATED: deprecated},
    )
    return decorator(func) if func is not None else decorator


def subcommands(func: Callable[..., Any] | None = None, *, name: str | None = None):
    """Mark a method as returning one CLI object whose commands nest under it."""
    decorator = _member("subcommands", name)
    return decorator(func) if func is not None else decorator


def _cli_members(obj: Any):
    for member_name in dir(obj):
        # Properties can load models or optional backends. Only bind members
        # after confirming that their static definition is a CLI command.
        definition = inspect.getattr_static(obj, member_name)
        if isinstance(definition, (staticmethod, classmethod)):
            definition = definition.__func__
        if not getattr(definition, CLI_KIND, None):
            continue
        available = getattr(definition, CLI_AVAILABLE, None)
        if available is not None and not available():
            continue
        member = getattr(obj, member_name)
        kind = getattr(member, CLI_KIND, None)
        if callable(member) and kind:
            cli_name = getattr(member, CLI_NAME, None) or member_name
            yield cli_name.replace("_", "-"), kind, member


def _owners_setting(func: Callable[..., Any], parameter: inspect.Parameter):
    """For an option left empty to mean "the task's setting", that setting: the
    value of the field of the same name on the object the command belongs to,
    for help to show as the default. Only fields are read, never properties,
    which can load models."""
    if parameter.default not in (None, ""):
        return None
    owner = getattr(func, "__self__", None)
    if parameter.name not in getattr(type(owner), "model_fields", {}):
        return None
    value = getattr(owner, parameter.name)
    if isinstance(value, Path):
        value = str(value)
    return value if isinstance(value, (int, float, str)) and value != "" else None


def _callable_schema(name: str, func: Callable[..., Any]) -> type:
    signature = inspect.signature(func)
    hints = get_type_hints(func, include_extras=True)
    schema_fields = []

    for parameter in signature.parameters.values():
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            raise TypeError(
                f"CLI command {func.__qualname__} cannot expose **{parameter.name}; "
                "declare typed parameters instead"
            )

        annotation = hints.get(parameter.name, str)
        if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            annotation = list[annotation]
            schema_fields.append(
                (parameter.name, annotation, field(default_factory=list))
            )
        elif parameter.default is inspect.Parameter.empty:
            schema_fields.append((parameter.name, annotation))
        else:
            base_type = annotation
            metadata = []
            if get_origin(annotation) is Annotated:
                base_type, *metadata = get_args(annotation)
            if any(item is Positional for item in metadata):
                metadata = [item for item in metadata if item is not Positional]
                option = Annotated[(base_type, *metadata, cappa.Arg())]
                schema_fields.append((parameter.name, option, parameter.default))
                continue
            if base_type is bool:
                cli_name = parameter.name.replace("_", "-")
                long = f"--{cli_name}/--no-{cli_name}"
            else:
                long = True
            setting = _owners_setting(func, parameter)
            if setting is not None:
                # cappa reads show_default as a format string.
                shown = str(setting).replace("{", "{{").replace("}", "}}")
                metadata = [
                    (
                        replace(item, show_default=shown)
                        if isinstance(item, cappa.Arg)
                        else item
                    )
                    for item in metadata
                ]
                if not any(isinstance(item, cappa.Arg) for item in metadata):
                    metadata.append(cappa.Arg(show_default=shown))
            if any(isinstance(item, cappa.Arg) for item in metadata):
                metadata = [
                    (
                        replace(item, long=long)
                        if isinstance(item, cappa.Arg)
                        and not item.long
                        and not item.short
                        else item
                    )
                    for item in metadata
                ]
            else:
                metadata.append(cappa.Arg(long=long))
            option = Annotated[(base_type, *metadata)]
            schema_fields.append((parameter.name, option, parameter.default))

    return make_dataclass(f"{name.title().replace('-', '')}Arguments", schema_fields)


def command_for_callable(name: str, func: Callable[..., Any]) -> cappa.Command:
    """Build a terminal Cappa command from a bound callable."""
    schema = _callable_schema(name, func)
    signature = inspect.signature(func)

    def invoke(parsed):
        values = {item.name: getattr(parsed, item.name) for item in fields(parsed)}
        positional = []
        keyword = {}
        for parameter in signature.parameters.values():
            value = values[parameter.name]
            if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
                positional.extend(value)
            elif parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
                positional.append(value)
            else:
                keyword[parameter.name] = value
        return func(*positional, **keyword)

    invoke.__annotations__ = {"parsed": schema}
    invoke.__name__ = f"invoke_{name.replace('-', '_')}"

    help, description = split_docstring(inspect.getdoc(func))
    return cappa.Command(
        schema,
        name=name,
        help=help,
        description=description,
        invoke=invoke,
    )


def split_docstring(doc: str | None) -> tuple[str | None, str | None]:
    """A docstring's summary, for listings, and the rest, for a command's own help.

    The summary is the first paragraph, joined into one line, so that a first
    sentence wrapped over two lines is kept whole.
    """
    if not doc:
        return None, None
    summary, _, rest = doc.strip().partition("\n\n")
    return " ".join(summary.split()), rest.strip() or None


def command_for_object(
    obj: Any,
    *,
    name: str | None = None,
    help: str | None = None,
    description: str | None = None,
) -> cappa.Command:
    """Recursively convert a decorated runtime object into a Cappa command."""
    options: dict[str, cappa.Command] = {}
    top_level: list[tuple[str, cappa.Command]] = []

    for cli_name, kind, member in _cli_members(obj):
        if kind == "command":
            options[cli_name] = command_for_callable(cli_name, member)
            continue
        if kind == "subcommands":
            member_help, member_description = split_docstring(inspect.getdoc(member))
            options[cli_name] = command_for_object(
                member(),
                name=cli_name,
                help=member_help,
                description=member_description,
            )
            continue

        children = member()
        if not isinstance(children, Mapping):
            raise TypeError(f"CLI group {member.__qualname__} must return a mapping")
        group_options = {
            str(child_name): command_for_object(
                child,
                name=str(child_name),
                help=_help_for(child),
            )
            for child_name, child in children.items()
        }
        heading = getattr(member, CLI_TOP_LEVEL, None)
        if heading is not None:
            for child_name, child_command in group_options.items():
                setattr(child_command.cmd_cls, CLI_HEADING, tuple(heading))
                top_level.append((child_name, child_command))
        member_help, member_description = split_docstring(inspect.getdoc(member))
        options[cli_name] = _group_command(
            cli_name,
            group_options,
            member_help,
            description=member_description,
            deprecated=getattr(member, CLI_DEPRECATED, False),
        )

    for child_name, child_command in top_level:
        if child_name in options:
            raise ValueError(
                f"The name {child_name!r} is used by more than one command: "
                "rename the task or artefact."
            )
        options[child_name] = child_command

    command_name = name or obj.__class__.__name__.lower()
    return _group_command(
        command_name, options, help or _help_for(obj), description=description
    )


def _help_for(obj: Any) -> str | None:
    """An object's own ``description`` if it has one, else its class docstring's first line."""
    description = getattr(obj, "description", None)
    if isinstance(description, str) and description:
        return description
    return split_docstring(inspect.getdoc(obj.__class__))[0]


def _group_command(
    name: str,
    options: Mapping[str, cappa.Command],
    help: str | None,
    description: str | None = None,
    deprecated: bool | str = False,
) -> cappa.Command:
    schema = make_dataclass(
        f"{name.title().replace('-', '')}Command",
        [("selected", Any, field(default=None))],
    )
    arguments = []
    if options:
        arguments.append(cappa.Subcommand(field_name="selected", options=options))
    return cappa.Command(
        schema,
        name=name,
        arguments=arguments,
        help=help,
        description=description,
        deprecated=deprecated,
    )


class GroupedHelpFormatter(HelpFormatter):
    """Cappa's help, with subcommands listed under the heading their schema names.

    Commands without a heading stay under their group's own (Subcommands);
    deprecated ones are marked as such.
    """

    def long(self, command: Any, prog: str) -> list[Any]:
        arg_groups = ArgGroup.collect(command)
        lines: list[Any] = [add_short_args(prog, arg_groups)]
        if command.help:
            lines.append(NewLine())
            lines.append(Padding(Markdown(f"**{command.help}**"), self.left_padding))
        if command.description:
            lines.append(NewLine())
            lines.append(Padding(Markdown(command.description), self.left_padding))
        lines.append(self._arguments(arg_groups))
        if command.epilog:
            lines.append(NewLine())
            lines.append(Padding(Markdown(command.epilog), self.left_padding))
        return lines

    def _arguments(self, arg_groups: list[ArgGroup]) -> Table:
        table = Table(box=None, expand=False, padding=self.left_padding)
        table.add_column(justify="left", ratio=1)
        table.add_column(style="cappa.help", ratio=2)
        console = Console()
        for arg_group in arg_groups:
            own = (0, arg_group.name)
            sections: dict[tuple[int, str], list] = {}
            for field_group in arg_group.field_groups:
                if field_group.args:
                    sections.setdefault(own, []).append(
                        (
                            Padding(
                                format_arg_name(field_group, ", "), self.left_padding
                            ),
                            format_args(console, self, *field_group.args),
                        )
                    )
                    continue
                for option in field_group.subcommand.available_options():
                    heading = getattr(option.cmd_cls, CLI_HEADING, own)
                    sections.setdefault(heading, []).append(self._subcommand(option))
            for (_, heading), rows in sorted(sections.items()):
                table.add_row(
                    Text(heading, style="cappa.group", justify="left"),
                    Text(style="cappa.group"),
                )
                for row in rows:
                    table.add_row(*row)
                table.add_row()
        return table

    def _subcommand(self, option: Any) -> tuple[Padding, str | None]:
        label = f"[cappa.subcommand]{option.real_name()}[/cappa.subcommand]"
        if option.deprecated:
            label += " (deprecated)"
        return Padding(label, self.left_padding), option.help


def invoke(obj: Any, argv: list[str] | None = None, *, name: str = "collectra"):
    """Build and invoke the recursive command tree for ``obj``."""
    return cappa.invoke(
        command_for_object(obj, name=name),
        argv=argv,
        help_formatter=GroupedHelpFormatter(),
    )
