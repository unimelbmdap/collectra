import os
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

import pytz
import typer as tp
import yaml
from rich import print
from rich.progress import track
from typing_extensions import Annotated

app = tp.Typer()


@app.command()
def convert_raw_img(
    imf: Annotated[
        str, tp.Option("--image_format", "-i", help="Image format to be searched for")
    ],
    format: Annotated[str, tp.Option("--format", "-f", help="Output file format")],
    folder: Annotated[
        Path, tp.Option("--folder", "-d", help="Path to folder containing images")
    ],
    first_label: Annotated[
        str, tp.Option("--first-label", "-l", help="First label name")
    ],
):
    from PIL import Image

    folder_path = Path(folder)
    folder_path.mkdir(parents=True, exist_ok=True)
    for image in track(folder.glob(f"*.{imf}")):
        results_yaml = {
            "collectra_results_metadata": {
                "timestamp": datetime.now(pytz.utc).isoformat(),
                "validation": False,
            },
            f"{first_label}": {"type": "collectra.Image", "data": image.name},
        }
        file_path = folder_path / f"{image.stem}.{format}"
        file_path.mkdir(parents=True, exist_ok=True)
        with open(file_path / "results.yaml", "w") as file:
            for result in results_yaml:
                yaml.dump(
                    {result: results_yaml[result]},
                    file,
                    default_flow_style=False,
                    sort_keys=False,
                )
                file.write("\n")
        img = Image.open(image)
        data = list(img.getdata())
        img_no_exif = Image.new(img.mode, img.size)
        img_no_exif.putdata(data)
        img_no_exif.save(folder_path / f"{image.stem}.{format}" / image.name)


def convert_image_objects(results_yaml: dict) -> dict:
    for key in results_yaml:
        data = results_yaml[key]
        if "type" in data:
            if data["type"] in ["ImageCrop", "Image"]:
                if "path" in data:
                    data["data"] = data.pop("path")
                elif "image" in data:
                    data["data"] = results_yaml[data.pop("image")]["data"]
                data["type"] = f"collectra.{data['type']}"
                if "items" in data:
                    for item in data["items"]:
                        item["data"] = data["data"]
                        item["type"] = data["type"]
                    results_yaml[key] = data["items"]
        #         data["type"] = "collectra.images.base.ImageCrop"
        #     elif data["type"] == "Image" or data["type"] == "collectra.images.Image":
        #         data["type"] = "collectra.images.base.Image"
        #         image_path = data["path"]
        # if "image" in data:
        #     new_data = {
        #         "type": data["type"],
        #         "path": image_path if image_path else data["image"],
        #     }
        #     data.pop("type", None)
        #     data.pop("image", None)
        #     new_data.update(data)
        #     results_yaml[key] = new_data
    return results_yaml


def modify_file(path):
    with open(path, "r") as file:
        results_yaml = yaml.safe_load(file)

    results_yaml = convert_image_objects(results_yaml)

    with open(path, "w") as file:
        for result in results_yaml:
            yaml.dump(
                {result: results_yaml[result]},
                file,
                default_flow_style=False,
                sort_keys=False,
            )
            file.write("\n")


def modify_zipfile(path):
    with tempfile.TemporaryDirectory() as tmpdirname:
        tmpdir = Path(tmpdirname)
        with zipfile.ZipFile(path, "r") as zip_ref:
            zip_ref.extractall(path=tmpdir)
            results_yaml_path = tmpdir / "results.yaml"
            modify_file(tmpdir)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zipf:
            for root, _, files in os.walk(tmpdir):
                for file in files:
                    zipf.write(os.path.join(root, file), file)


@app.command()
def modify_results_file(
    format: Annotated[str, tp.Option("--format", "-f", help="File format")],
    path: Annotated[
        Path,
        tp.Option("--path", "-p", help="Path to folder containing results.yaml files"),
    ],
):
    if path.is_dir():
        if "results.yaml" in [f.name for f in path.iterdir()]:
            modify_file(path / "results.yaml")
        else:
            for file in path.glob(f"*.{format}"):
                if file.is_dir():
                    modify_file(file / "results.yaml")
                elif file.is_file():
                    modify_zipfile(file)
    if path.is_file() and path.suffix == f".{format}":
        modify_zipfile(path)


@app.command()
def show(
    path: Annotated[str, tp.Option("--path", "-p", help="collectra file path")],
    label: Annotated[
        str, tp.Option("--label", "-l", help="label of the original image")
    ],
    font_path: Annotated[
        str, tp.Option("--font", "-f", help="Font to be used for text display")
    ],
    font_size: Annotated[
        int,
        tp.Option("--font-size", "-fs", help="Font size to be used for text display"),
    ] = 48,
    save: Annotated[bool, tp.Option("--save", help="Save the drawn images")] = False,
    output: Annotated[
        str, tp.Option("--output", help="The folder to save the detected images")
    ] = "detected_images",
):
    """Display the original image with crops and labels from the results.yaml annotation file.

    Args:
        path (Path): Path to the collectra file containing annotations.

    """
    from PIL import ImageDraw, ImageFont

    from collectra import Image, ImageCrop
    from collectra.utils import change_dir, load_class_from_string

    file_path = Path(path)
    font = ImageFont.truetype(font_path, size=font_size)
    if not file_path.exists() or not file_path.is_dir():
        raise ValueError("File does not exist or is invalid, exiting...")
    with change_dir(file_path):
        with open("results.yaml", "r") as f:
            data = yaml.safe_load(f)
        value = data.pop(label, None)
        if (
            value is None
            or "type" not in value
            or load_class_from_string(value["type"]) != Image
        ):
            raise ValueError(
                "This file does not contain a base image to draw on! Exiting..."
            )
        original_image = Image(name=label, parents=[], data=value["data"])
        image_pil = original_image.pil()
        if image_pil.mode != "RGB":
            image_pil = image_pil.convert("RGB")
        draw = ImageDraw.Draw(image_pil)

        for key, values in data.items():
            if not isinstance(values, list):
                values = [values]
            try:
                for value in values:
                    if (
                        not isinstance(value, dict)
                        or "type" not in value
                        or load_class_from_string(value["type"]) != ImageCrop
                    ):
                        continue
                    image_crop = original_image.make_crop(
                        name=key,
                        x_center=float(value["x_center"]),
                        y_center=float(value["y_center"]),
                        width_relative=float(value["width_relative"]),
                        height_relative=float(value["height_relative"]),
                    )
                    coordinates = image_crop.coordinates()
                    draw.rectangle(coordinates, outline="blue", width=8)
                    left, upper, _, _ = coordinates
                    upper = (
                        upper - font_size * 1.1 if upper - font_size * 1.1 >= 0 else 0
                    )
                    draw.text((left, upper), key, fill="red", font=font)
            except Exception as e:
                print(f"Error processing label '{key}': {e}")
                return
    if save:
        Path(output).mkdir(parents=True, exist_ok=True)
        image_pil.save(Path(output) / f"{file_path.stem}.jpg")
    else:
        image_pil.show()


@app.command()
def legacy_fix(
    folder: Annotated[
        Path,
        tp.Option(
            "--folder", "-d", help="Path to folder containing legacy collectra files"
        ),
    ],
    format: Annotated[
        str, tp.Option("--format", "-f", help="File format of collectra files")
    ],
):
    for image in track(folder.glob(f"*.{format}")):
        results_yaml_path = ""
        if not image.is_dir():
            raise Warning(f"Expected directory for image: {image}")
        results_yaml_path = image / "results.yaml"
        with open(results_yaml_path, "r") as file:
            results_yaml = yaml.safe_load(file)
        results_yaml = convert_image_objects(results_yaml)
        with open(results_yaml_path, "w") as file:
            for result in results_yaml:
                yaml.dump(
                    {result: results_yaml[result]},
                    file,
                    default_flow_style=False,
                    sort_keys=False,
                )
                file.write("\n")


if __name__ == "__main__":
    app()
