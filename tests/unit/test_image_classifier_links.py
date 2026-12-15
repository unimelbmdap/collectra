import pytest
import yaml

from collectra import Image, ImageClassifierTorchvision, Link, Pipeline
from collectra.types.base import ArtefactNode


def make_image(tmp_path, name="Palynomorph", filename="image.jpg"):
    from PIL import Image as PillowImage

    path = tmp_path / filename
    PillowImage.new("RGB", (12, 12), "white").save(path)
    return Image(name=name, id=f"{name}15", data=path)


def test_classifier_output_nodes_are_typed_as_links(tmp_path):
    make_image(tmp_path)
    pipeline_file = tmp_path / "pipeline.yaml"
    pipeline_file.write_text(
        yaml.safe_dump(
            {
                "collectra_pipeline_metadata": {
                    "name": "Palynomorph",
                    "ext": "palynomorph",
                    "version": "1.0",
                },
                "Palynomorph": {
                    "type": "collectra.Image",
                    "data": "image.jpg",
                },
                "palynomorph_classifier": {
                    "type": "collectra.ImageClassifierTorchvision",
                    "model": "resnet18",
                    "input": "Palynomorph",
                    "output": ["Algae", "Fungi", "Pollen"],
                },
            },
            sort_keys=False,
        )
    )
    pipeline = Pipeline.from_file(pipeline_file)
    pipeline.connect()

    for name in ("Algae", "Fungi", "Pollen"):
        node = pipeline.node_manager.resolve_node(name)
        assert isinstance(node, ArtefactNode)
        assert node.types == {Link}


def test_link_loaded_from_yaml_can_bind_to_first_parent(tmp_path):
    image = make_image(tmp_path)
    result_dir = tmp_path / "sample.palynomorph"
    result_dir.mkdir()
    (result_dir / "results.yaml").write_text(
        yaml.safe_dump(
            {
                "collectra_results_metadata": {},
                "Fungi": {
                    "type": "collectra.Link",
                    "id": "Fungi1",
                    "parents": image.id,
                },
            }
        )
    )
    node = ArtefactNode("Fungi", types={Link})
    node.process("Fungi", result_dir)
    link = next(iter(node.items.values()))

    assert type(link) is Link
    assert link.target is None
    assert link.bind({image.id: image}) is image
    assert isinstance(link, Image)


def test_classifier_training_uses_link_node_name_as_class(tmp_path):
    image = make_image(tmp_path)
    link = Link(name="Fungi", id="Fungi1", parents=[image.id])
    task = ImageClassifierTorchvision("classifier", model="unused.pt")

    training = task.prepare_training_inputs(
        [],
        [image],
        {"sample": [link]},
        {"sample": [image]},
    )

    assert training == [link]
    assert link.target is image
    assert isinstance(link, Image)
    assert link.name == "Fungi"


def test_link_resolves_through_multiple_links(tmp_path):
    image = make_image(tmp_path)
    fungi = Link(name="Fungi", id="Fungi1", parents=[image.id], target=image)
    bulbilspore = Link(
        name="Bulbilspore", id="Bulbilspore1", parents=[fungi.id], target=fungi
    )

    assert bulbilspore.resolve() is image
    assert isinstance(bulbilspore, Image)
    assert bulbilspore.get_path() == image.get_path()


def test_link_reports_cycles():
    first = Link(name="First", id="First1", parents=["Second1"])
    second = Link(name="Second", id="Second1", parents=["First1"])
    first.target = second
    second.target = first

    with pytest.raises(RuntimeError, match="Cyclic Link chain.*First1.*Second1"):
        first.resolve()


def test_classifier_training_resolves_link_to_link(tmp_path):
    image = make_image(tmp_path)
    image.partition = "training"
    # YAML's compact ``parents: id`` form deserializes as a scalar string.
    fungi = Link(name="Fungi", id="Fungi1", parents=image.id)
    bulbilspore = Link(name="Bulbilspore", id="Bulbilspore1", parents=fungi.id)
    task = ImageClassifierTorchvision("classifier", model="unused.pt")

    training = task.prepare_training_inputs(
        [],
        [fungi, image],
        {"sample": [bulbilspore]},
        {"sample": [fungi, image]},
    )

    assert training == [bulbilspore]
    assert bulbilspore.target is fungi
    assert fungi.target is image
    assert bulbilspore.resolve() is image
    assert bulbilspore.partition == "training"
    assert fungi.parent_id == image.id
    assert bulbilspore.parent_id == fungi.id


def test_classifier_training_reports_missing_link_parent(tmp_path):
    image = make_image(tmp_path)
    link = Link(name="Fungi", id="Fungi1", parents=["missing-parent"])
    task = ImageClassifierTorchvision("classifier", model="unused.pt")

    with pytest.raises(ValueError, match="Fungi1.*missing parent.*missing-parent"):
        task.prepare_training_inputs(
            [],
            [image],
            {"sample": [link]},
            {"sample": [image]},
        )


def test_image_crop_reports_empty_pixel_geometry(tmp_path):
    image = make_image(tmp_path)
    crop = image.make_crop(
        x_center=0.5,
        y_center=0.5,
        width_relative=0.0,
        height_relative=0.25,
        name="Palynomorph",
    )
    crop.source_file = tmp_path / "invalid.palynomorph"

    with pytest.raises(ValueError) as error:
        crop.pil()

    message = str(error.value)
    assert crop.id in message
    assert "invalid.palynomorph" in message
    assert str(image.get_path()) in message
    assert "width=0.0" in message


def test_unclassified_file_is_ignored_for_link_training(tmp_path):
    image = make_image(tmp_path)
    result_dir = tmp_path / "unclassified.palynomorph"
    result_dir.mkdir()
    (result_dir / "results.yaml").write_text(
        yaml.safe_dump(
            {
                "collectra_results_metadata": {"partition": "training"},
                "image": {
                    "type": "collectra.Image",
                    "id": "image",
                    "data": str(image.get_path()),
                },
                "Palynomorph": {
                    "type": "collectra.ImageCrop",
                    "id": "Palynomorph1",
                    "parents": "image",
                    "data": str(image.get_path()),
                    "x_center": 0.5,
                    "y_center": 0.5,
                    "width_relative": 0.1,
                    "height_relative": 0.1,
                },
            }
        )
    )
    output_nodes = [
        ArtefactNode(name, types={Link})
        for name in ("Algae", "Dinocyst", "Fungi", "Pollen", "Spore", "TCT")
    ]

    assert ArtefactNode.batch_process(result_dir, output_nodes) == []

    negative_samples = ArtefactNode.batch_process(
        result_dir,
        output_nodes,
        include_unlabelled=True,
    )
    assert len(negative_samples) == 1
    assert isinstance(negative_samples[0], Image)


def test_classifier_rejects_negative_min_size(tmp_path):
    task = ImageClassifierTorchvision("classifier", model="unused.pt")

    with pytest.raises(ValueError, match="min_size cannot be negative"):
        task._prepare_assets(
            ["Pollen"], tmp_path / "training", "validation", "", min_size=-1
        )
