"""Tests for the series label helpers shared by the image and video evaluations."""

import json
from pathlib import Path

import pytest

from hma import series_labels_utils as shared
from hma.image import series_labels_utils as image_labels
from hma.video import series_labels_utils as video_labels


def touch(root: Path, *names: str) -> None:
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")


class TestGetMediaFiles:
    def test_filters_by_extension_case_insensitively(self, tmp_path):
        touch(tmp_path, "a.JPG", "b.png", "c.mp4", "d.txt")
        assert [Path(p).name for p in image_labels.get_image_files(tmp_path)] == ["a.JPG", "b.png"]
        assert [Path(p).name for p in video_labels.get_video_files(tmp_path)] == ["c.mp4"]

    def test_recurses_into_series_folders(self, tmp_path):
        touch(tmp_path, "s1/a.mp4", "s1/b.mp4", "s2/c.mp4", "top.mp4")
        assert [Path(p).name for p in video_labels.get_video_files(tmp_path)] == ["a.mp4", "b.mp4", "c.mp4", "top.mp4"]

    def test_stays_flat_without_series_folders(self, tmp_path):
        touch(tmp_path, "a.mp4", "empty/readme.txt")
        assert [Path(p).name for p in video_labels.get_video_files(tmp_path)] == ["a.mp4"]

    def test_is_sorted_and_unique(self, tmp_path):
        touch(tmp_path, "s/b.mp4", "s/a.mp4")
        files = video_labels.get_video_files(tmp_path)
        assert files == sorted(set(files))


class TestFindSeries:
    def test_one_series_per_folder_with_at_least_two_files(self, tmp_path):
        touch(tmp_path, "s1/a.mp4", "s1/b.mp4", "s2/c.mp4", "s3/d.mp4", "s3/e.mp4", "s3/notes.txt")
        series = video_labels.find_video_series(tmp_path)
        assert list(series) == ["s1", "s3"]
        assert [Path(p).name for p in series["s3"]] == ["d.mp4", "e.mp4"]

    def test_video_paths_are_the_ones_get_video_files_finds(self, tmp_path):
        touch(tmp_path, "s1/a.mp4", "s1/b.mp4")
        found = video_labels.get_video_files(tmp_path)
        assert sum(video_labels.find_video_series(tmp_path).values(), []) == found

    def test_relative_input_keeps_its_form(self, tmp_path, monkeypatch):
        touch(tmp_path, "vids/s1/a.mp4", "vids/s1/b.mp4")
        monkeypatch.chdir(tmp_path)
        assert video_labels.find_video_series(Path("vids"))["s1"] == ["vids/s1/a.mp4", "vids/s1/b.mp4"]
        assert video_labels.get_video_files(Path("vids")) == ["vids/s1/a.mp4", "vids/s1/b.mp4"]

    def test_paths_can_be_relative_to_the_series_root(self, tmp_path):
        touch(tmp_path, "vids/s1/a.mp4", "vids/s1/sub/b.mp4")
        series = shared.find_series(tmp_path / "vids", shared.VIDEO_EXTENSIONS, relative=True)
        assert series == {"s1": ["s1/a.mp4", "s1/sub/b.mp4"]}

    def test_no_series_is_an_error(self, tmp_path):
        touch(tmp_path, "s1/a.mp4")
        with pytest.raises(ValueError, match="No series"):
            video_labels.find_video_series(tmp_path)


class TestImageLabels:
    @pytest.fixture(autouse=True)
    def no_labels_path(self, monkeypatch):
        monkeypatch.delenv("LABELS_PATH", raising=False)

    def test_the_bundled_images_use_the_bundled_labels(self, tmp_path):
        found = image_labels.labels_path(image_labels.BUNDLED_IMAGE_DIR, tmp_path)
        assert found == image_labels.BUNDLED_LABELS and found.exists()
        assert not list(tmp_path.iterdir())

    def test_the_bundled_labels_name_images_relative_to_their_folder(self):
        names = sum(json.loads(image_labels.BUNDLED_LABELS.read_text()).values(), [])
        assert all((image_labels.BUNDLED_IMAGE_DIR / name).is_file() for name in names)

    def test_a_given_labels_file_wins(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LABELS_PATH", str(tmp_path / "given.json"))
        assert image_labels.labels_path(image_labels.BUNDLED_IMAGE_DIR, tmp_path) == tmp_path / "given.json"

    def test_other_folders_get_labels_built_into_the_results_folder(self, tmp_path):
        touch(tmp_path, "media/s1/a.png", "media/s1/b.png", "media/s2/c.png", "media/loose.png")
        built = image_labels.labels_path(tmp_path / "media", tmp_path / "results")
        assert built == tmp_path / "results" / image_labels.BUILT_LABELS_FILENAME
        assert json.loads(built.read_text()) == {"s1": ["s1/a.png", "s1/b.png"]}

    def test_a_folder_without_series_has_no_labels(self, tmp_path):
        touch(tmp_path, "media/a.png", "media/b.png", "media/s1/c.png")
        assert image_labels.labels_path(tmp_path / "media", tmp_path / "results") is None
        assert not (tmp_path / "results").exists()

    def test_an_image_is_named_by_its_path_in_the_image_folder(self, tmp_path):
        assert shared.relative_name(tmp_path / "media/s1/a.png", tmp_path / "media") == "s1/a.png"
        assert shared.relative_name("media/a.png", Path("./media")) == "a.png"
