"""Detection crops are given their source image before training."""

from types import SimpleNamespace

import pytest
from PIL import Image as PillowImage

from collectra import Image
from collectra.tasks.machine_learning.training import prepare_object_detection_inputs


@pytest.fixture
def page(tmp_path):
    path = tmp_path / "page.jpg"
    PillowImage.new("RGB", (20, 20), "white").save(path)
    return Image(name="page", id="page1", data=path)


def crop_of(page, parents):
    crop = page.make_crop(0.5, 0.5, 0.25, 0.25, name="human")
    crop.parents = parents
    return crop


def test_images_are_returned_as_they_are(page):
    assert prepare_object_detection_inputs([page], [page], {}, {}) == [page]


def test_a_crop_with_one_parent_gets_that_image_as_its_source(page):
    crop = crop_of(page, [page.id])
    assert prepare_object_detection_inputs([crop], [page], {}, {}) == [crop]
    assert crop.source_parent is page


def test_a_parent_given_as_a_single_id_is_found_too(page):
    crop = crop_of(page, page.id)
    prepare_object_detection_inputs([crop], [page], {}, {})
    assert crop.source_parent is page


def test_a_crop_with_several_parents_is_left_alone(page):
    crop = crop_of(page, [page.id, "other"])
    prepare_object_detection_inputs([crop], [page], {}, {})
    assert getattr(crop, "source_parent", None) is None


def test_a_missing_parent_is_reported_by_name(page):
    crop = crop_of(page, ["gone"])
    with pytest.raises(ValueError, match="'gone'.*not found"):
        prepare_object_detection_inputs([crop], [page], {}, {})


def test_something_that_is_not_an_image_or_crop_is_rejected():
    with pytest.raises(TypeError, match="t1 is not an ImageCrop"):
        prepare_object_detection_inputs([SimpleNamespace(id="t1")], [], {}, {})
