"""Phone photo download: what is written, what is removed, and what is never touched."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tryon.reconstruct.pipeline import category_from_name
from tryon.wardrobe.photos import PhotoSync, RemoteItem, SupabasePhotos

JPEG = b"\xff\xd8front"


def item(updated: str = "t1", kind: str = "tshirt") -> RemoteItem:
    return RemoteItem("3dc72364-908f-4f25-b9f6-96be6cbbd582", kind, updated, {"front": "f", "back": "b"})


class Source:
    def __init__(self, items: list[RemoteItem]) -> None:
        self.items = items
        self.files = {"f": JPEG, "b": b"\xff\xd8back"}
        self.downloads = 0
        self.offline = False

    def list_items(self) -> list[RemoteItem]:
        if self.offline:
            raise ConnectionError("offline")
        return self.items

    def download(self, path: str) -> bytes:
        self.downloads += 1
        return self.files[path]


@pytest.fixture
def env(tmp_path: Path):
    source = Source([item()])
    inputs, wardrobe = tmp_path / "inputs", tmp_path / "wardrobe"
    sync = PhotoSync(source, inputs, wardrobe, tmp_path / "state.json")
    return source, sync, inputs / item().folder_name, inputs, wardrobe


def test_new_item_gets_front_and_back(env) -> None:
    _, sync, folder, _, _ = env
    assert sync.sync_once() == 1
    assert sorted(p.name for p in folder.iterdir()) == ["back.jpg", "front.jpg"]


def test_unchanged_item_is_not_downloaded_again(env) -> None:
    source, sync, *_ = env
    sync.sync_once()
    assert sync.sync_once() == 0
    assert source.downloads == 2


def test_retaken_photo_replaces_the_old_one(env) -> None:
    source, sync, folder, _, _ = env
    sync.sync_once()
    source.items = [item("t2")]
    source.files["f"] = b"\xff\xd8retaken"
    assert sync.sync_once() == 1
    assert (folder / "front.jpg").read_bytes() == b"\xff\xd8retaken"


def test_edit_without_new_photos_changes_no_file(env) -> None:
    source, sync, folder, _, _ = env
    sync.sync_once()
    before = (folder / "front.jpg").stat().st_mtime_ns
    source.items = [item("t2")]
    assert sync.sync_once() == 0
    assert (folder / "front.jpg").stat().st_mtime_ns == before


def test_item_deleted_on_the_phone_is_removed_with_its_build(env) -> None:
    source, sync, folder, _, wardrobe = env
    sync.sync_once()
    (wardrobe / folder.name).mkdir(parents=True)
    source.items = []
    assert sync.sync_once() == 1
    assert not folder.exists()
    assert not (wardrobe / folder.name).exists()


def test_offline_removes_nothing(env) -> None:
    source, sync, folder, _, _ = env
    sync.sync_once()
    source.offline = True
    with pytest.raises(ConnectionError):
        sync.sync_once()
    assert folder.is_dir()


def test_hand_made_folders_are_never_touched(env) -> None:
    source, sync, _, inputs, _ = env
    mine = inputs / "tshirt_001"
    mine.mkdir(parents=True)
    source.items = []
    sync.sync_once()
    assert mine.is_dir()


def test_corrected_type_moves_the_garment(env) -> None:
    source, sync, folder, inputs, _ = env
    sync.sync_once()
    source.items = [item("t2", "sweatshirt")]
    sync.sync_once()
    assert not folder.exists()
    assert (inputs / item(kind="sweatshirt").folder_name / "front.jpg").is_file()


def test_failed_download_leaves_no_folder(env) -> None:
    source, sync, folder, _, _ = env
    del source.files["b"]
    assert sync.sync_once() == 0
    assert not folder.exists()


def test_non_jpeg_is_skipped(env) -> None:
    source, sync, folder, _, _ = env
    source.files["f"] = b"<html>"
    assert sync.sync_once() == 0
    assert not folder.exists()


@pytest.mark.parametrize("kind", ["tshirt", "sweatshirt", "pants"])
def test_folder_names_are_understood_by_the_builder(kind: str) -> None:
    assert category_from_name(item(kind=kind).folder_name) is not None


def test_query_is_limited_to_the_signed_in_user() -> None:
    client = MagicMock()
    query = client.table.return_value.select.return_value.eq
    query.return_value.execute.return_value.data = [
        {
            "id": "a",
            "garment_type": "tshirt",
            "front_photo_path": "f",
            "back_photo_path": "b",
            "updated_at": "t",
        },
        {
            "id": "b",
            "garment_type": None,
            "front_photo_path": None,
            "back_photo_path": None,
            "updated_at": "t",
        },
    ]
    repo = MagicMock()
    repo.signed_in.return_value = (client, "me")
    assert [i.id for i in SupabasePhotos(repo).list_items()] == ["a"]
    query.assert_called_once_with("user_id", "me")
