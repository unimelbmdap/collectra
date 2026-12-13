"""Barcode decoding preserves identifiers and works without a region detector."""

import sys
from types import SimpleNamespace

import pytest
from PIL import Image as PILImage

from collectra import BarcodeReader, Image, Pipeline, Text


def image_file(tmp_path, pil, name="sheet"):
    path = tmp_path / f"{name}.png"
    pil.save(path)
    return Image(name=name, data=path)


def test_barcode_reader_preserves_values_positions_and_source(monkeypatch, tmp_path):
    image = image_file(tmp_path, PILImage.new("RGB", (500, 200), "white"))
    points = [
        SimpleNamespace(x=x, y=y) for x, y in [(20, 30), (180, 30), (180, 80), (20, 80)]
    ]
    barcode = SimpleNamespace(
        text="00012345",
        format="Code128",
        orientation=180,
        position=SimpleNamespace(
            top_left=points[0],
            top_right=points[1],
            bottom_right=points[2],
            bottom_left=points[3],
        ),
    )
    calls = []

    def decode(pil, **options):
        calls.append((pil.size, options))
        return [barcode]

    monkeypatch.setitem(sys.modules, "zxingcpp", SimpleNamespace(read_barcodes=decode))
    (result,) = BarcodeReader("read", output="barcode_value").run(image)
    assert isinstance(result, Text)
    assert result.name == "barcode_value"
    assert result.data == "00012345"
    assert result.parents == [image.id]
    assert result.barcode_format == "Code128"
    assert result.barcode_position == [[20, 30], [180, 30], [180, 80], [20, 80]]
    assert result.barcode_rotation == 180
    assert calls == [((500, 200), {"try_rotate": True, "try_invert": True})]
    assert Text(**result.model_dump()).barcode_position == result.barcode_position


def test_barcode_reader_reports_missing_dependency(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "zxingcpp", None)
    image = image_file(tmp_path, PILImage.new("RGB", (200, 100), "white"))
    with pytest.raises(ImportError, match="pip install zxing-cpp"):
        BarcodeReader("read").run(image)


def test_barcode_reader_rejects_non_images():
    with pytest.raises(TypeError, match="Image"):
        BarcodeReader("read").run("not an image")


def encoded(value, fmt="Code128"):
    import zxingcpp

    # Generate actual symbols, not images of their human-readable captions.
    if hasattr(zxingcpp, "create_barcode"):
        return PILImage.fromarray(
            zxingcpp.create_barcode(
                value, getattr(zxingcpp.BarcodeFormat, fmt)
            ).to_image(scale=4)
        )
    return PILImage.fromarray(
        zxingcpp.write_barcode(
            getattr(zxingcpp.BarcodeFormat, fmt),
            value,
            160 if fmt == "QRCode" else 700,
            160,
        )
    )


@pytest.mark.parametrize("angle", [0, 90, 180, 270, 17])
def test_real_barcode_at_different_angles(tmp_path, angle):
    pil = encoded("P00057790").rotate(angle, expand=True, fillcolor="white")
    image = image_file(tmp_path, pil)
    results = BarcodeReader("read").run(image)
    assert [r.data for r in results] == ["P00057790"]


def test_multiple_real_barcodes_are_separate_results(tmp_path):
    canvas = PILImage.new("RGB", (900, 650), "white")
    canvas.paste(encoded("P00057790"), (80, 70))
    canvas.paste(encoded("00012345"), (80, 350))
    image = image_file(tmp_path, canvas)
    results = BarcodeReader("read").run(image)
    assert sorted(r.data for r in results) == ["00012345", "P00057790"]
    assert all(r.parents == [image.id] for r in results)


def test_no_barcode_returns_no_result(tmp_path):
    image = image_file(tmp_path, PILImage.new("RGB", (700, 250), "white"))
    assert BarcodeReader("read").run(image) == []


def test_reads_a_crop_and_qr_code(tmp_path):
    canvas = PILImage.new("RGB", (1000, 600), "white")
    qr = encoded("https://example.org/specimens/0001", "QRCode")
    canvas.paste(qr, (100, 100))
    image = image_file(tmp_path, canvas)
    crop = image.make_crop(0.3, 0.4, 0.5, 0.6, name="label")
    results = BarcodeReader("read").run(crop)
    assert [r.data for r in results] == ["https://example.org/specimens/0001"]
    assert results[0].parents == [crop.id]


def test_pipeline_saves_and_reloads_decoded_values(tmp_path):
    source = tmp_path / "input.png"
    encoded("00012345").save(source)
    pipeline = Pipeline(
        "Barcodes",
        "collectra",
        "1",
        path=str(tmp_path),
        reader={
            "type": "collectra.BarcodeReader",
            "input": "page",
            "output": "barcode_value",
        },
    )
    pipeline.cli_run([str(source)], output=tmp_path / "out")
    import yaml

    saved = yaml.safe_load((tmp_path / "out/input.collectra/results.yaml").read_text())
    value = saved["barcode_value"]
    assert value["data"] == "00012345"
    assert value["parents"] == "page"
    assert len(value["barcode_position"]) == 4
    assert (
        Text(
            **{k: v for k, v in value.items() if k != "type"}, name="barcode_value"
        ).data
        == "00012345"
    )
