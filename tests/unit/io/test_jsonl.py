from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from coola.io import JsonlLoader, JsonlSaver, JsonSaver, load_jsonl, save_jsonl
from coola.testing.marks import numpy_available
from coola.utils.imports import is_numpy_available

if TYPE_CHECKING:
    from pathlib import Path

if is_numpy_available():
    import numpy as np

RECORDS = [{"key": 1}, {"key": 2, "other": "abc"}]


@pytest.fixture(scope="module")
def path_jsonl(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("tmp").joinpath("data.jsonl")
    save_jsonl(RECORDS, path)
    return path


#################################
#     Tests for JsonlLoader     #
#################################


def test_jsonl_loader_repr() -> None:
    assert repr(JsonlLoader()) == "JsonlLoader(encoding='utf-8')"


def test_jsonl_loader_str() -> None:
    assert str(JsonlLoader()) == "JsonlLoader(encoding=utf-8)"


def test_jsonl_loader_equal_true() -> None:
    assert JsonlLoader().equal(JsonlLoader())


def test_jsonl_loader_equal_false_encoding() -> None:
    assert not JsonlLoader().equal(JsonlLoader(encoding="latin-1"))


def test_jsonl_loader_equal_false_other_class() -> None:
    assert not JsonlLoader().equal(JsonlSaver())


def test_jsonl_loader_load(path_jsonl: Path) -> None:
    assert JsonlLoader().load(path_jsonl) == [{"key": 1}, {"key": 2, "other": "abc"}]


def test_jsonl_loader_load_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    path.write_text("")
    assert JsonlLoader().load(path) == []


def test_jsonl_loader_load_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    path.write_text('{"a": 1}\n\n  \n{"a": 2}\n')
    assert JsonlLoader().load(path) == [{"a": 1}, {"a": 2}]


def test_jsonl_loader_load_non_dict_records(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    path.write_text('1\n"abc"\n[1, 2]\n')
    assert JsonlLoader().load(path) == [1, "abc", [1, 2]]


def test_jsonl_loader_load_invalid_line(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    path.write_text('{"a": 1}\n{oops\n')
    with pytest.raises(ValueError, match=r"Expecting property name"):
        JsonlLoader().load(path)


def test_jsonl_loader_load_encoding(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    path.write_bytes('{"key": "é"}\n'.encode("latin-1"))
    assert JsonlLoader(encoding="latin-1").load(path) == [{"key": "é"}]


def test_jsonl_loader_load_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"data.jsonl"):
        JsonlLoader().load(tmp_path / "data.jsonl")


################################
#     Tests for JsonlSaver     #
################################


def test_jsonl_saver_repr() -> None:
    assert repr(JsonlSaver()) == "JsonlSaver(encoding='utf-8', allow_nan=False, jsonable=False)"


def test_jsonl_saver_str() -> None:
    assert str(JsonlSaver()) == "JsonlSaver(encoding=utf-8, allow_nan=False, jsonable=False)"


def test_jsonl_saver_equal_true() -> None:
    assert JsonlSaver().equal(JsonlSaver())


def test_jsonl_saver_equal_false_jsonable() -> None:
    assert not JsonlSaver().equal(JsonlSaver(jsonable=True))


def test_jsonl_saver_equal_false_other_class() -> None:
    assert not JsonlSaver().equal(JsonSaver())


def test_jsonl_saver_save_content(tmp_path: Path) -> None:
    path = tmp_path / "tmp" / "data.jsonl"
    JsonlSaver().save(RECORDS, path)
    assert path.read_text() == '{"key": 1}\n{"key": 2, "other": "abc"}\n'


def test_jsonl_saver_save_empty(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    JsonlSaver().save([], path)
    assert path.read_text() == ""


def test_jsonl_saver_save_generator(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    JsonlSaver().save(({"a": i} for i in range(2)), path)
    assert load_jsonl(path) == [{"a": 0}, {"a": 1}]


def test_jsonl_saver_save_file_exist(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    save_jsonl(RECORDS, path)
    with pytest.raises(FileExistsError, match=r"path .* already exists."):
        JsonlSaver().save(RECORDS, path)


def test_jsonl_saver_save_exist_ok(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    save_jsonl(RECORDS, path)
    JsonlSaver().save([{"new": 1}], path, exist_ok=True)
    assert load_jsonl(path) == [{"new": 1}]


@pytest.mark.parametrize("data", ["abc", b"abc", {"a": 1}, 42])
def test_jsonl_saver_save_invalid_data(tmp_path: Path, data: Any) -> None:
    path = tmp_path / "data.jsonl"
    with pytest.raises(TypeError, match=r"Expected an iterable of records"):
        JsonlSaver().save(data, path)
    assert not path.exists()


def test_jsonl_saver_save_not_serializable_keeps_target(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    save_jsonl(RECORDS, path)
    with pytest.raises(TypeError, match=r"not JSON serializable"):
        JsonlSaver().save([{"a": 1}, {"a": object()}], path, exist_ok=True)
    assert load_jsonl(path) == RECORDS


def test_jsonl_saver_save_nan_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"Out of range float values"):
        JsonlSaver().save([{"a": float("nan")}], tmp_path / "data.jsonl")


def test_jsonl_saver_save_allow_nan(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    JsonlSaver(allow_nan=True).save([{"a": float("inf")}], path)
    assert path.read_text() == '{"a": Infinity}\n'


@numpy_available
def test_jsonl_saver_save_jsonable(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    JsonlSaver(jsonable=True).save([{"a": np.array([1, 2])}], path)
    assert load_jsonl(path) == [{"a": [1, 2]}]


def test_jsonl_saver_save_encoding(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    JsonlSaver(encoding="latin-1").save([{"key": "é"}], path)
    assert path.read_bytes() == b'{"key": "\\u00e9"}\n'


################################
#     Tests for load_jsonl     #
################################


def test_load_jsonl(path_jsonl: Path) -> None:
    assert load_jsonl(path_jsonl) == RECORDS


def test_load_jsonl_encoding(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    path.write_bytes('{"key": "é"}\n'.encode("latin-1"))
    assert load_jsonl(path, encoding="latin-1") == [{"key": "é"}]


################################
#     Tests for save_jsonl     #
################################


def test_save_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    save_jsonl(RECORDS, path)
    assert load_jsonl(path) == RECORDS


def test_save_jsonl_fsync(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    save_jsonl(RECORDS, path, fsync=True)
    assert load_jsonl(path) == RECORDS


def test_save_jsonl_file_exist(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    save_jsonl(RECORDS, path)
    with pytest.raises(FileExistsError, match=r"path .* already exists."):
        save_jsonl(RECORDS, path)


def test_save_jsonl_exist_ok(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    save_jsonl(RECORDS, path)
    save_jsonl([{"new": 1}], path, exist_ok=True)
    assert load_jsonl(path) == [{"new": 1}]
