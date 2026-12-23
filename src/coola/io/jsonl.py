r"""Contain JSON Lines (JSONL) data loaders and savers.

A JSONL file has one JSON value per line. The loader returns the list of
the values and the saver writes an iterable of values.
"""

from __future__ import annotations

__all__ = ["JsonlLoader", "JsonlSaver", "load_jsonl", "save_jsonl"]

import json
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

from coola.io.base import BaseFileSaver, BaseLoader
from coola.jsonable import to_jsonable

if TYPE_CHECKING:
    import os
    from pathlib import Path


DEFAULT_ENCODING = "utf-8"


class JsonlLoader(BaseLoader[list[Any]]):
    r"""Implement a data loader to load the records of a JSONL file.

    Each non-blank line of the file is parsed as a JSON value.

    Args:
        encoding: The encoding of the file, which should be the one
            used to save it. Defaults to ``"utf-8"``.

    Example:
        ```pycon
        >>> import tempfile
        >>> from pathlib import Path
        >>> from coola.io import save_jsonl, JsonlLoader
        >>> with tempfile.TemporaryDirectory() as tmpdir:
        ...     path = Path(tmpdir).joinpath("data.jsonl")
        ...     save_jsonl([{"key": 1}, {"key": 2}], path)
        ...     data = JsonlLoader().load(path)
        ...     data
        ...
        [{'key': 1}, {'key': 2}]

        ```
    """

    def __init__(self, encoding: str = DEFAULT_ENCODING) -> None:
        self._encoding = encoding

    def _display_fields(self) -> dict[str, Any]:
        return {"encoding": self._encoding}

    def _load(self, path: Path) -> list[Any]:
        with path.open(encoding=self._encoding) as file:
            return [json.loads(line) for line in file if line.strip()]


class JsonlSaver(BaseFileSaver[Iterable[Any]]):
    r"""Implement a file saver to save records in a JSONL file.

    Each record is written on its own line.

    Args:
        encoding: The file encoding to use when writing the file.
            Defaults to ``"utf-8"``.
        allow_nan: If ``False`` (the default), ``NaN`` and infinite
            floats raise a ``ValueError``, because the file would not be
            valid JSON. If ``True``, they are written as the
            non-standard ``NaN``/``Infinity`` tokens.
        jsonable: If ``True``, each record is converted with
            ``coola.jsonable.to_jsonable`` before it is written.
            Defaults to ``False``.

    Raises:
        TypeError: (when saving) if the data is a ``str``, ``bytes`` or
            a mapping instead of an iterable of records, or if a record
            is not JSON serializable.

    Example:
        ```pycon
        >>> import tempfile
        >>> from pathlib import Path
        >>> from coola.io import JsonlSaver, JsonlLoader
        >>> with tempfile.TemporaryDirectory() as tmpdir:
        ...     path = Path(tmpdir).joinpath("data.jsonl")
        ...     JsonlSaver().save([{"key": 1}, {"key": 2}], path)
        ...     data = JsonlLoader().load(path)
        ...     data
        ...
        [{'key': 1}, {'key': 2}]

        ```
    """

    def __init__(
        self,
        encoding: str = DEFAULT_ENCODING,
        *,
        allow_nan: bool = False,
        jsonable: bool = False,
    ) -> None:
        self._encoding = encoding
        self._allow_nan = allow_nan
        self._jsonable = jsonable

    def _display_fields(self) -> dict[str, Any]:
        return {
            "encoding": self._encoding,
            "allow_nan": self._allow_nan,
            "jsonable": self._jsonable,
        }

    def _save_file(self, to_save: Iterable[Any], path: Path) -> None:
        if isinstance(to_save, str | bytes | Mapping) or not isinstance(to_save, Iterable):
            msg = f"Expected an iterable of records (e.g. a list), but received {type(to_save)}"
            raise TypeError(msg)
        with path.open(mode="w", encoding=self._encoding) as file:
            for record in to_save:
                if self._jsonable:
                    record = to_jsonable(record)  # noqa: PLW2901
                file.write(json.dumps(record, allow_nan=self._allow_nan))
                file.write("\n")


def load_jsonl(path: str | os.PathLike[str], encoding: str = DEFAULT_ENCODING) -> list[Any]:
    r"""Load the records from a given JSONL file.

    Args:
        path: The path to the JSONL file. A ``str`` or any path-like object is converted to a ``Path``.
        encoding: The encoding of the file. Defaults to ``"utf-8"``.

    Returns:
        The list of the records, one per non-blank line.

    Example:
        ```pycon
        >>> import tempfile
        >>> from pathlib import Path
        >>> from coola.io import save_jsonl, load_jsonl
        >>> with tempfile.TemporaryDirectory() as tmpdir:
        ...     path = Path(tmpdir).joinpath("data.jsonl")
        ...     save_jsonl([{"key": 1}, {"key": 2}], path)
        ...     data = load_jsonl(path)
        ...     data
        ...
        [{'key': 1}, {'key': 2}]

        ```
    """
    return JsonlLoader(encoding=encoding).load(path)


def save_jsonl(
    to_save: Iterable[Any],
    path: str | os.PathLike[str],
    *,
    encoding: str = DEFAULT_ENCODING,
    exist_ok: bool = False,
    fsync: bool = False,
    allow_nan: bool = False,
    jsonable: bool = False,
) -> None:
    r"""Save the given records in a JSONL file, one record per line.

    Args:
        to_save: The iterable of records to write (e.g. a list of
            dictionaries).
        path: The path where to write the JSONL file. A ``str`` or any path-like object is converted to a ``Path``.
        encoding: The file encoding to use when writing the file.
            Defaults to ``"utf-8"``.
        exist_ok: If ``exist_ok`` is ``False`` (the default),
            ``FileExistsError`` is raised if the target file
            already exists. If ``exist_ok`` is ``True``,
            ``FileExistsError`` will not be raised unless the
            given path already exists in the file system and is
            not a file.
        fsync: If ``True``, flush the data to the disk before committing
            the file, so it survives a power failure or a system crash.
            It is slower. Defaults to ``False``.
        allow_nan: If ``False`` (the default), ``NaN`` and infinite
            floats raise a ``ValueError``. If ``True``, they are
            written as the non-standard ``NaN``/``Infinity`` tokens.
        jsonable: If ``True``, convert each record with
            ``coola.jsonable.to_jsonable`` before it is written.
            Defaults to ``False``.

    Raises:
        FileExistsError: if the file already exists.
        TypeError: if ``to_save`` is a ``str``, ``bytes`` or a mapping,
            or a record is not JSON serializable.
        ValueError: if a record has a ``NaN`` or an infinite float and
            ``allow_nan`` is ``False``.

    Example:
        ```pycon
        >>> import tempfile
        >>> from pathlib import Path
        >>> from coola.io import save_jsonl, load_jsonl
        >>> with tempfile.TemporaryDirectory() as tmpdir:
        ...     path = Path(tmpdir).joinpath("data.jsonl")
        ...     save_jsonl([{"key": 1}, {"key": 2}], path)
        ...     data = load_jsonl(path)
        ...     data
        ...
        [{'key': 1}, {'key': 2}]

        ```
    """
    JsonlSaver(encoding=encoding, allow_nan=allow_nan, jsonable=jsonable).save(
        to_save, path, exist_ok=exist_ok, fsync=fsync
    )
