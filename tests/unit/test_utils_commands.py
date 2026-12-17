"""The ``utils`` script keeps its general commands; the YOLO ones are in collectra_yolo."""

from utils.main import app


def command_names():
    return {command.callback.__name__ for command in app.registered_commands}


def test_the_utils_script_keeps_its_general_commands():
    assert {
        "convert_raw_img",
        "modify_results_file",
        "show",
        "legacy_fix",
    } <= command_names()


def test_the_commands_for_yolo_datasets_are_not_in_the_utils_script():
    assert not {"convert", "cluster"} & command_names()
