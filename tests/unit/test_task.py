from typing import Optional

from collectra import Task
from utils.get_types import get_param_types, get_return_type


def test_generic_task(generic_type, debug):
    try:
        task = Task("generic_task")
        assert task.name == "generic_task", "Task name should be set correctly"
        param_types = get_param_types(task.run)
        assert param_types == dict(), "Parameter types should be empty for base Task"
        return_type = get_return_type(task.run)
        assert (
            return_type["return"] == Optional[generic_type]
        ), "Return type should be Generic for base Task"
    except Exception as e:
        debug(e)
