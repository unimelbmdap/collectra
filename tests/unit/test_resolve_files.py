"""Finding a run's input files: images, and results folders, but nothing inside those."""

from collectra.utils import resolve_files

EXTENSIONS = [".jpg", ".grapto"]


def names(files, root):
    return sorted(str(f.relative_to(root)) for f in files)


def test_files_in_a_folder_and_its_subfolders_are_found(tmp_path):
    (tmp_path / "a.jpg").touch()
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.jpg").touch()
    (tmp_path / "notes.txt").touch()
    assert names(resolve_files([tmp_path], EXTENSIONS), tmp_path) == [
        "a.jpg",
        "sub/b.jpg",
    ]


def test_a_results_folder_is_one_input_and_its_contents_are_not_searched(tmp_path):
    page = tmp_path / "a.grapto"
    page.mkdir()
    (page / "a.jpg").touch()
    (page / "b.grapto").mkdir()
    assert names(resolve_files([tmp_path], EXTENSIONS), tmp_path) == ["a.grapto"]


def test_results_folders_in_subfolders_are_found_without_their_contents(tmp_path):
    batch = tmp_path / "batch"
    batch.mkdir()
    (batch / "a.grapto").mkdir()
    (batch / "a.grapto" / "a.jpg").touch()
    (batch / "c.jpg").touch()
    assert names(resolve_files([tmp_path], EXTENSIONS), tmp_path) == [
        "batch/a.grapto",
        "batch/c.jpg",
    ]


def test_a_results_folder_given_directly_is_used_as_it_is(tmp_path):
    page = tmp_path / "a.grapto"
    page.mkdir()
    (page / "a.jpg").touch()
    assert resolve_files([page], EXTENSIONS) == [page]


def test_a_file_given_directly_is_used_when_its_type_is_accepted(tmp_path):
    (tmp_path / "a.jpg").touch()
    (tmp_path / "a.txt").touch()
    assert resolve_files([tmp_path / "a.jpg", tmp_path / "a.txt"], EXTENSIONS) == [
        tmp_path / "a.jpg"
    ]


def test_missing_paths_are_skipped_with_a_warning(tmp_path, caplog):
    with caplog.at_level("WARNING", logger="collectra"):
        assert resolve_files([tmp_path / "gone"], EXTENSIONS) == []
    assert "does not exist" in caplog.text


def test_files_are_found_in_order(tmp_path):
    for name in ("c.jpg", "a.jpg", "b.jpg"):
        (tmp_path / name).touch()
    assert [f.name for f in resolve_files([tmp_path], EXTENSIONS)] == [
        "a.jpg",
        "b.jpg",
        "c.jpg",
    ]
