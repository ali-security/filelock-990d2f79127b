from __future__ import annotations

import errno
import inspect
import logging
import os
import subprocess  # noqa: S404  # only fixed-argument, no-shell icacls runs below
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from errno import EIO, ENOSYS, EWOULDBLOCK
from functools import partial
from inspect import getframeinfo, stack
from pathlib import Path, PurePath
from stat import S_IFDIR, S_IMODE, S_ISVTX, S_IWGRP, S_IWOTH, S_IWUSR, filemode
from types import SimpleNamespace, TracebackType
from typing import TYPE_CHECKING, Any, Callable, Union
from uuid import uuid4
from weakref import WeakValueDictionary

import pytest

from filelock import BaseFileLock, FileLock, SoftFileLock, Timeout, UnixFileLock, WindowsFileLock, _unix

if TYPE_CHECKING:
    import ctypes
    from collections.abc import Iterator

    from pytest_mock import MockerFixture


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
@pytest.mark.parametrize("path_type", [str, PurePath, Path])
@pytest.mark.parametrize("filename", ["a", "new/b", "new2/new3/c"])
def test_simple(
    lock_type: type[BaseFileLock],
    path_type: type[str | Path],
    filename: str,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)

    # test lock creation by passing a `str`
    lock_path = tmp_path / filename
    lock = lock_type(path_type(lock_path))
    with lock as locked:
        assert lock.is_locked
        assert lock is locked
    assert not lock.is_locked

    assert caplog.messages == [
        f"Attempting to acquire lock {id(lock)} on {lock_path}",
        f"Lock {id(lock)} acquired on {lock_path}",
        f"Attempting to release lock {id(lock)} on {lock_path}",
        f"Lock {id(lock)} released on {lock_path}",
    ]
    assert [r.levelno for r in caplog.records] == [logging.DEBUG, logging.DEBUG, logging.DEBUG, logging.DEBUG]
    assert [r.name for r in caplog.records] == ["filelock", "filelock", "filelock", "filelock"]
    assert logging.getLogger("filelock").level == logging.NOTSET


@contextmanager
def make_ro(path: Path) -> Iterator[None]:
    write = S_IWUSR | S_IWGRP | S_IWOTH
    path.chmod(path.stat().st_mode & ~write)
    yield
    path.chmod(path.stat().st_mode | write)


@pytest.fixture
def tmp_path_ro(tmp_path: Path) -> Iterator[Path]:
    with make_ro(tmp_path):
        yield tmp_path


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
@pytest.mark.skipif(sys.platform == "win32", reason="Windows does not have read only folders")
@pytest.mark.skipif(
    sys.platform != "win32" and os.geteuid() == 0,
    reason="Cannot make a read only file (that the current user: root can't read)",
)
def test_ro_folder(lock_type: type[BaseFileLock], tmp_path_ro: Path) -> None:
    lock = lock_type(str(tmp_path_ro / "a"))
    with pytest.raises(PermissionError, match="Permission denied"):
        lock.acquire()


@pytest.fixture
def tmp_file_ro(tmp_path: Path) -> Iterator[Path]:
    filename = tmp_path / "a"
    filename.write_text("")
    with make_ro(filename):
        yield filename


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
@pytest.mark.skipif(
    sys.platform != "win32" and os.geteuid() == 0,
    reason="Cannot make a read only file (that the current user: root can't read)",
)
def test_ro_file(lock_type: type[BaseFileLock], tmp_file_ro: Path) -> None:
    lock = lock_type(str(tmp_file_ro))
    with pytest.raises(PermissionError, match="Permission denied"):
        lock.acquire()


WindowsOnly = pytest.mark.skipif(sys.platform != "win32", reason="Windows only")


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
@pytest.mark.parametrize(
    ("expected_error", "match", "bad_lock_file"),
    [
        # WindowsFileLock raises the real Win32 error now, so accept its wording alongside os.open's; NtCreateFile's
        # path translation rejects an empty name as invalid rather than missing.
        pytest.param(
            OSError,
            "No such file or directory:|cannot find the (path|file)|Invalid argument|syntax is incorrect",
            "",
            id="blank_filename",
        ),
        pytest.param(ValueError, "embedded null (byte|character)", "\0", id="null_byte"),
        # Should be PermissionError on Windows
        (
            pytest.param(PermissionError, "Permission denied:", ".", id="current_directory")
            if sys.platform == "win32"
            # Should be IsADirectoryError on MacOS and Linux
            else (
                pytest.param(IsADirectoryError, "Is a directory", ".", id="current_directory")
                if sys.platform in {"darwin", "linux"}
                # Should be some type of OSError at least on other operating systems
                else pytest.param(OSError, None, ".", id="current_directory")
            )
        ),
    ]
    + [
        pytest.param(OSError, "Invalid argument|syntax is incorrect", i, id=f"invalid_{i}", marks=WindowsOnly)
        for i in '<>:"|?*\a'
    ]
    + [pytest.param(PermissionError, "Permission denied:", i, id=f"permission_{i}", marks=WindowsOnly) for i in "/\\"],
)
@pytest.mark.timeout(5)  # timeout in case of infinite loop
def test_bad_lock_file(
    lock_type: type[BaseFileLock],
    expected_error: type[Exception],
    match: str,
    bad_lock_file: str,
) -> None:
    lock = lock_type(bad_lock_file)

    with pytest.raises(expected_error, match=match):
        lock.acquire()


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_nested_context_manager(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # lock is not released before the most outer with statement that locked the lock, is left
    lock_path = tmp_path / "a"
    lock = lock_type(str(lock_path))

    with lock as lock_1:
        assert lock.is_locked
        assert lock is lock_1

        with lock as lock_2:
            assert lock.is_locked
            assert lock is lock_2

            with lock as lock_3:
                assert lock.is_locked
                assert lock is lock_3

            assert lock.is_locked
        assert lock.is_locked
    assert not lock.is_locked


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_nested_acquire(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # lock is not released before the most outer with statement that locked the lock, is left
    lock_path = tmp_path / "a"
    lock = lock_type(str(lock_path))

    with lock.acquire() as lock_1:
        assert lock.is_locked
        assert lock is lock_1

        with lock.acquire() as lock_2:
            assert lock.is_locked
            assert lock is lock_2

            with lock.acquire() as lock_3:
                assert lock.is_locked
                assert lock is lock_3

            assert lock.is_locked
        assert lock.is_locked
    assert not lock.is_locked


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_nested_forced_release(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # acquires the lock using a with-statement and releases the lock before leaving the with-statement
    lock_path = tmp_path / "a"
    lock = lock_type(str(lock_path))

    with lock:
        assert lock.is_locked

        lock.acquire()
        assert lock.is_locked

        lock.release(force=True)
        assert not lock.is_locked
    assert not lock.is_locked


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_nested_contruct(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # lock is re-entrant for a given file even if it is constructed multiple times
    lock_path = tmp_path / "a"

    with lock_type(str(lock_path), is_singleton=True, timeout=2) as lock_1:
        assert lock_1.is_locked

        with lock_type(str(lock_path), is_singleton=True, timeout=2) as lock_2:
            assert lock_2 is lock_1
            assert lock_2.is_locked

        assert lock_1.is_locked

    assert not lock_1.is_locked


_ExcInfoType = Union[tuple[type[BaseException], BaseException, TracebackType], tuple[None, None, None]]


class ExThread(threading.Thread):
    def __init__(self, target: Callable[[], None], name: str) -> None:
        super().__init__(target=target, name=name)
        self.ex: _ExcInfoType | None = None

    def run(self) -> None:
        try:
            super().run()
        except Exception:  # noqa: BLE001 # pragma: no cover
            self.ex = sys.exc_info()  # pragma: no cover

    def join(self, timeout: float | None = None) -> None:
        super().join(timeout=timeout)
        if self.ex is not None:
            raise RuntimeError from self.ex[1]  # pragma: no cover


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_threaded_shared_lock_obj(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # Runs 100 threads, which need the filelock. The lock must be acquired if at least one thread required it and
    # released, as soon as all threads stopped.
    lock_path = tmp_path / "a"
    lock = lock_type(str(lock_path))

    def thread_work() -> None:
        for _ in range(100):
            with lock:
                assert lock.is_locked

    threads = [ExThread(target=thread_work, name=f"t{i}") for i in range(100)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not lock.is_locked


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
@pytest.mark.skipif(hasattr(sys, "pypy_version_info") and sys.platform == "win32", reason="deadlocks randomly")
def test_threaded_lock_different_lock_obj(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # Runs multiple threads, which acquire the same lock file with a different FileLock object. When thread group 1
    # acquired the lock, thread group 2 must not hold their lock.

    def t_1() -> None:
        for _ in range(1000):
            with lock_1:
                assert lock_1.is_locked
                assert not lock_2.is_locked

    def t_2() -> None:
        for _ in range(1000):
            with lock_2:
                assert not lock_1.is_locked
                assert lock_2.is_locked

    lock_path = tmp_path / "a"
    lock_1, lock_2 = lock_type(str(lock_path)), lock_type(str(lock_path))
    threads = [(ExThread(t_1, f"t1_{i}"), ExThread(t_2, f"t2_{i}")) for i in range(10)]

    for thread_1, thread_2 in threads:
        thread_1.start()
        thread_2.start()
    for thread_1, thread_2 in threads:
        thread_1.join()
        thread_2.join()

    assert not lock_1.is_locked
    assert not lock_2.is_locked


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_timeout(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # raises Timeout error when the lock cannot be acquired
    lock_path = tmp_path / "a"
    lock_1, lock_2 = lock_type(str(lock_path)), lock_type(str(lock_path))

    # acquire lock 1
    lock_1.acquire()
    assert lock_1.is_locked
    assert not lock_2.is_locked

    # try to acquire lock 2
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."):
        lock_2.acquire(timeout=0.1)
    assert not lock_2.is_locked
    assert lock_1.is_locked

    # release lock 1
    lock_1.release()
    assert not lock_1.is_locked
    assert not lock_2.is_locked


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_non_blocking(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # raises Timeout error when the lock cannot be acquired
    lock_path = tmp_path / "a"
    lock_1, lock_2 = lock_type(str(lock_path)), lock_type(str(lock_path))
    lock_3 = lock_type(str(lock_path), blocking=False)
    lock_4 = lock_type(str(lock_path), timeout=0)
    lock_5 = lock_type(str(lock_path), blocking=False, timeout=-1)

    # acquire lock 1
    lock_1.acquire()
    assert lock_1.is_locked
    assert not lock_2.is_locked
    assert not lock_3.is_locked
    assert not lock_4.is_locked
    assert not lock_5.is_locked

    # try to acquire lock 2
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."):
        lock_2.acquire(blocking=False)
    assert not lock_2.is_locked
    assert lock_1.is_locked

    # try to acquire pre-parametrized `blocking=False` lock 3 with `acquire`
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."):
        lock_3.acquire()
    assert not lock_3.is_locked
    assert lock_1.is_locked

    # try to acquire pre-parametrized `blocking=False` lock 3 with context manager
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."), lock_3:
        pass
    assert not lock_3.is_locked
    assert lock_1.is_locked

    # try to acquire pre-parametrized `timeout=0` lock 4 with `acquire`
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."):
        lock_4.acquire()
    assert not lock_4.is_locked
    assert lock_1.is_locked

    # try to acquire pre-parametrized `timeout=0` lock 4 with context manager
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."), lock_4:
        pass
    assert not lock_4.is_locked
    assert lock_1.is_locked

    # blocking precedence over timeout
    # try to acquire pre-parametrized `timeout=-1,blocking=False` lock 5 with `acquire`
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."):
        lock_5.acquire()
    assert not lock_5.is_locked
    assert lock_1.is_locked

    # try to acquire pre-parametrized `timeout=-1,blocking=False` lock 5 with context manager
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."), lock_5:
        pass
    assert not lock_5.is_locked
    assert lock_1.is_locked

    # release lock 1
    lock_1.release()
    assert not lock_1.is_locked
    assert not lock_2.is_locked
    assert not lock_3.is_locked
    assert not lock_4.is_locked
    assert not lock_5.is_locked


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_default_timeout(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # test if the default timeout parameter works
    lock_path = tmp_path / "a"
    lock_1, lock_2 = lock_type(str(lock_path)), lock_type(str(lock_path), timeout=0.1)
    assert lock_2.timeout == 0.1

    # acquire lock 1
    lock_1.acquire()
    assert lock_1.is_locked
    assert not lock_2.is_locked

    # try to acquire lock 2
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."):
        lock_2.acquire()
    assert not lock_2.is_locked
    assert lock_1.is_locked

    lock_2.timeout = 0
    assert lock_2.timeout == 0

    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."):
        lock_2.acquire()
    assert not lock_2.is_locked
    assert lock_1.is_locked

    # release lock 1
    lock_1.release()
    assert not lock_1.is_locked
    assert not lock_2.is_locked


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_context_release_on_exc(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # lock is released when an exception is thrown in a with-statement
    lock_path = tmp_path / "a"
    lock = lock_type(str(lock_path))

    try:
        with lock as lock_1:
            assert lock is lock_1
            assert lock.is_locked
            raise ValueError  # noqa: TRY301
    except ValueError:
        assert not lock.is_locked


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_acquire_release_on_exc(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # lock is released when an exception is thrown in a acquire statement
    lock_path = tmp_path / "a"
    lock = lock_type(str(lock_path))

    try:
        with lock.acquire() as lock_1:
            assert lock is lock_1
            assert lock.is_locked
            raise ValueError  # noqa: TRY301
    except ValueError:
        assert not lock.is_locked


@pytest.mark.skipif(hasattr(sys, "pypy_version_info"), reason="del() does not trigger GC in PyPy")
@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_del(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    # lock is released when the object is deleted
    lock_path = tmp_path / "a"
    lock_1, lock_2 = lock_type(str(lock_path)), lock_type(str(lock_path))

    # acquire lock 1
    lock_1.acquire()
    assert lock_1.is_locked
    assert not lock_2.is_locked

    # try to acquire lock 2
    with pytest.raises(Timeout, match=r"The file lock '.*' could not be acquired."):
        lock_2.acquire(timeout=0.1)

    # delete lock 1 and try to acquire lock 2 again
    del lock_1

    lock_2.acquire()
    assert lock_2.is_locked

    lock_2.release()


def test_cleanup_soft_lock(tmp_path: Path) -> None:
    # tests if the lock file is removed after use
    lock_path = tmp_path / "a"

    with SoftFileLock(lock_path):
        assert lock_path.exists()
    assert not lock_path.exists()


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_poll_intervall_deprecated(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    lock_path = tmp_path / "a"
    lock = lock_type(str(lock_path))

    with pytest.deprecated_call(match="use poll_interval instead of poll_intervall") as checker:
        lock.acquire(poll_intervall=0.05)  # the deprecation warning will be captured by the checker
        frame_info = getframeinfo(stack()[0][0])  # get frame info of current file and lineno (+1 than the above lineno)
        for warning in checker:
            if warning.filename == frame_info.filename and warning.lineno + 1 == frame_info.lineno:  # pragma: no cover
                break
        else:  # pragma: no cover
            pytest.fail("No warnings of stacklevel=2 matching.")


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_context_decorator(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    lock_path = tmp_path / "a"
    lock = lock_type(str(lock_path))

    @lock
    def decorated_method() -> None:
        assert lock.is_locked

    assert not lock.is_locked
    decorated_method()
    assert not lock.is_locked


def test_lock_mode(tmp_path: Path) -> None:
    # test file lock permissions are independent of umask
    lock_path = tmp_path / "a.lock"
    lock = FileLock(str(lock_path), mode=0o666)

    # set umask so permissions can be anticipated
    initial_umask = os.umask(0o022)
    try:
        lock.acquire()
        assert lock.is_locked

        mode = filemode(lock_path.stat().st_mode)
        assert mode == "-rw-rw-rw-"
    finally:
        os.umask(initial_umask)

    lock.release()


def test_lock_mode_soft(tmp_path: Path) -> None:
    # test soft lock permissions are dependent of umask
    lock_path = tmp_path / "a.lock"
    lock = SoftFileLock(str(lock_path), mode=0o666)

    # set umask so permissions can be anticipated
    initial_umask = os.umask(0o022)
    try:
        lock.acquire()
        assert lock.is_locked

        mode = filemode(lock_path.stat().st_mode)
        if sys.platform == "win32":
            assert mode == "-rw-rw-rw-"
        else:
            assert mode == "-rw-r--r--"
    finally:
        os.umask(initial_umask)

    lock.release()


def test_umask(tmp_path: Path) -> None:
    lock_path = tmp_path / "a.lock"
    lock = FileLock(str(lock_path), mode=0o666)

    initial_umask = os.umask(0)
    os.umask(initial_umask)

    lock.acquire()
    assert lock.is_locked

    current_umask = os.umask(0)
    os.umask(current_umask)
    assert initial_umask == current_umask

    lock.release()


def test_umask_soft(tmp_path: Path) -> None:
    lock_path = tmp_path / "a.lock"
    lock = SoftFileLock(str(lock_path), mode=0o666)

    initial_umask = os.umask(0)
    os.umask(initial_umask)

    lock.acquire()
    assert lock.is_locked

    current_umask = os.umask(0)
    os.umask(current_umask)
    assert initial_umask == current_umask

    lock.release()


def test_wrong_platform(tmp_path: Path) -> None:
    assert not inspect.isabstract(UnixFileLock)
    assert not inspect.isabstract(WindowsFileLock)
    assert inspect.isabstract(BaseFileLock)

    lock_type = UnixFileLock if sys.platform == "win32" else WindowsFileLock
    lock = lock_type(tmp_path / "lockfile")

    with pytest.raises(NotImplementedError):
        lock.acquire()
    with pytest.raises(NotImplementedError):
        lock._release()  # noqa: SLF001


@pytest.mark.skipif(sys.platform == "win32", reason="flock not run on windows")
def test_flock_not_implemented_unix(tmp_path: Path, mocker: MockerFixture) -> None:
    mocker.patch("fcntl.flock", side_effect=OSError(ENOSYS, "mock error"))
    with pytest.raises(NotImplementedError), FileLock(tmp_path / "a.lock"):
        pass


def test_soft_errors(tmp_path: Path, mocker: MockerFixture) -> None:
    mocker.patch("os.open", side_effect=OSError(ENOSYS, "mock error"))
    with pytest.raises(OSError, match="mock error"):
        SoftFileLock(tmp_path / "a.lock").acquire()


def _check_file_read_write(txt_file: Path) -> None:
    for _ in range(3):
        uuid = str(uuid4())
        txt_file.write_text(uuid)
        assert txt_file.read_text() == uuid


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_thrashing_with_thread_pool_passing_lock_to_threads(tmp_path: Path, lock_type: type[BaseFileLock]) -> None:
    def mess_with_file(lock_: BaseFileLock) -> None:
        with lock_:
            _check_file_read_write(txt_file)

    lock_file, txt_file = tmp_path / "test.txt.lock", tmp_path / "test.txt"
    lock = lock_type(lock_file)
    with ThreadPoolExecutor() as executor:
        results = [executor.submit(mess_with_file, lock) for _ in range(100)]
    assert all(r.result() is None for r in results)


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_thrashing_with_thread_pool_global_lock(tmp_path: Path, lock_type: type[BaseFileLock]) -> None:
    def mess_with_file() -> None:
        with lock:
            _check_file_read_write(txt_file)

    lock_file, txt_file = tmp_path / "test.txt.lock", tmp_path / "test.txt"
    lock = lock_type(lock_file)
    with ThreadPoolExecutor() as executor:
        results = [executor.submit(mess_with_file) for _ in range(100)]

    assert all(r.result() is None for r in results)


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_thrashing_with_thread_pool_lock_recreated_in_each_thread(
    tmp_path: Path,
    lock_type: type[BaseFileLock],
) -> None:
    def mess_with_file() -> None:
        with lock_type(lock_file):
            _check_file_read_write(txt_file)

    lock_file, txt_file = tmp_path / "test.txt.lock", tmp_path / "test.txt"
    with ThreadPoolExecutor() as executor:
        results = [executor.submit(mess_with_file) for _ in range(100)]

    assert all(r.result() is None for r in results)


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_lock_can_be_non_thread_local(
    tmp_path: Path,
    lock_type: type[BaseFileLock],
) -> None:
    lock = lock_type(tmp_path / "test.lock", thread_local=False)

    for _ in range(2):
        thread = threading.Thread(target=lock.acquire, kwargs={"timeout": 2})
        thread.start()
        thread.join()

    assert lock.lock_counter == 2

    lock.release(force=True)


def test_subclass_compatibility(tmp_path: Path) -> None:
    class MyFileLock(FileLock):
        def __init__(
            self,
            lock_file: str | os.PathLike[str],
            timeout: float = -1,
            mode: int = 0o644,
            thread_local: bool = True,
            my_param: int = 0,
            **kwargs: dict[str, Any],  # noqa: ARG002
        ) -> None:
            super().__init__(lock_file, timeout, mode, thread_local, blocking=True, is_singleton=True)
            self.my_param = my_param

    lock_path = tmp_path / "a"
    MyFileLock(str(lock_path), my_param=1)

    class MySoftFileLock(SoftFileLock):
        def __init__(
            self,
            lock_file: str | os.PathLike[str],
            timeout: float = -1,
            mode: int = 0o644,
            thread_local: bool = True,
            my_param: int = 0,
            **kwargs: dict[str, Any],  # noqa: ARG002
        ) -> None:
            super().__init__(lock_file, timeout, mode, thread_local, blocking=True, is_singleton=True)
            self.my_param = my_param

    MySoftFileLock(str(lock_path), my_param=1)


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_singleton_and_non_singleton_locks_are_distinct(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    lock_path = tmp_path / "a"
    lock_1 = lock_type(str(lock_path), is_singleton=False)
    assert lock_1.is_singleton is False

    lock_2 = lock_type(str(lock_path), is_singleton=True)
    assert lock_2.is_singleton is True
    assert lock_2 is not lock_1


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_singleton_locks_are_the_same(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    lock_path = tmp_path / "a"
    lock_1 = lock_type(str(lock_path), is_singleton=True)

    lock_2 = lock_type(str(lock_path), is_singleton=True)
    assert lock_2 is lock_1


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_singleton_locks_are_distinct_per_lock_file(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    lock_path_1 = tmp_path / "a"
    lock_1 = lock_type(str(lock_path_1), is_singleton=True)

    lock_path_2 = tmp_path / "b"
    lock_2 = lock_type(str(lock_path_2), is_singleton=True)
    assert lock_1 is not lock_2


@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_singleton_locks_must_be_initialized_with_the_same_args(lock_type: type[BaseFileLock], tmp_path: Path) -> None:
    lock_path = tmp_path / "a"
    args: dict[str, Any] = {"timeout": -1, "mode": 0o644, "thread_local": True, "blocking": True}
    alternate_args: dict[str, Any] = {"timeout": 10, "mode": 0, "thread_local": False, "blocking": False}

    lock = lock_type(str(lock_path), is_singleton=True, **args)

    for arg_name in args:
        general_msg = "Singleton lock instances cannot be initialized with differing arguments"
        altered_args = args.copy()
        altered_args[arg_name] = alternate_args[arg_name]
        with pytest.raises(ValueError, match=general_msg) as exc_info:
            lock_type(str(lock_path), is_singleton=True, **altered_args)
        exc_info.match(arg_name)  # ensure specific non-matching argument is included in exception text
    del lock, exc_info


@pytest.mark.skipif(hasattr(sys, "pypy_version_info"), reason="del() does not trigger GC in PyPy")
@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_singleton_locks_are_deleted_when_no_external_references_exist(
    lock_type: type[BaseFileLock],
    tmp_path: Path,
) -> None:
    lock_path = tmp_path / "a"
    lock = lock_type(str(lock_path), is_singleton=True)

    assert lock_type._instances == {str(lock_path): lock}  # noqa: SLF001
    del lock
    assert lock_type._instances == {}  # noqa: SLF001


@pytest.mark.skipif(hasattr(sys, "pypy_version_info"), reason="del() does not trigger GC in PyPy")
@pytest.mark.parametrize("lock_type", [FileLock, SoftFileLock])
def test_singleton_instance_tracking_is_unique_per_subclass(lock_type: type[BaseFileLock]) -> None:
    class Lock1(lock_type):  # type: ignore[valid-type, misc]
        pass

    class Lock2(lock_type):  # type: ignore[valid-type, misc]
        pass

    assert isinstance(Lock1._instances, WeakValueDictionary)  # noqa: SLF001
    assert isinstance(Lock2._instances, WeakValueDictionary)  # noqa: SLF001
    assert Lock1._instances is not Lock2._instances  # noqa: SLF001


def test_singleton_locks_when_inheriting_init_is_called_once(tmp_path: Path) -> None:
    init_calls = 0

    class MyFileLock(FileLock):
        def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
            super().__init__(*args, **kwargs)
            nonlocal init_calls
            init_calls += 1

    lock_path = tmp_path / "a"
    lock1 = MyFileLock(str(lock_path), is_singleton=True)
    lock2 = MyFileLock(str(lock_path), is_singleton=True)

    assert lock1 is lock2
    assert init_calls == 1


def test_file_lock_positional_argument(tmp_path: Path) -> None:
    class FilePathLock(FileLock):
        def __init__(self, file_path: str) -> None:
            super().__init__(file_path + ".lock")

    lock_path = tmp_path / "a"
    lock = FilePathLock(str(lock_path))
    assert lock.lock_file == str(lock_path) + ".lock"


def _symlink_or_skip(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except NotImplementedError:  # PyPy before 3.9 has no os.symlink on Windows, so call the Win32 API directly
        if sys.platform == "win32":  # only the Windows-only tests get here; the guard narrows ctypes.WinDLL for mypy
            import ctypes

            create_symbolic_link = ctypes.WinDLL("kernel32", use_last_error=True).CreateSymbolicLinkW
            create_symbolic_link.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
            create_symbolic_link.restype = ctypes.c_ubyte
            # 0x2 is SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE, honoured when Developer Mode is on
            if create_symbolic_link(str(link), str(target), 0x2):
                return
        pytest.skip("cannot create symlinks (needs Developer Mode or administrator)")
    except OSError:
        pytest.skip("cannot create symlinks (needs Developer Mode or administrator)")


@WindowsOnly
def test_windows_reparse_point_lock_file_rejected(tmp_path: Path) -> None:
    target = tmp_path / "target.txt"
    target.write_text("sensitive", encoding="utf-8")
    link = tmp_path / "resource.lock"
    _symlink_or_skip(link, target)

    with pytest.raises(OSError, match="reparse point"):
        FileLock(link).acquire()

    assert target.read_text(encoding="utf-8") == "sensitive"


@WindowsOnly
def test_windows_dangling_reparse_point_lock_file_rejected(tmp_path: Path) -> None:
    # a dangling symlink planted at the lock path must not make the lock create the file it points to
    target = tmp_path / "target.txt"
    link = tmp_path / "resource.lock"
    _symlink_or_skip(link, target)

    with pytest.raises(OSError, match="reparse point"):
        FileLock(link, timeout=0).acquire()

    assert not target.exists()


@WindowsOnly  # pragma: win32 cover
def test_windows_nonblocking_acquire_does_not_wait_for_oplock(tmp_path: Path, mocker: MockerFixture) -> None:
    nt_open = mocker.patch("filelock._windows._nt_open", return_value=(0, 0x00000108), autospec=True)

    with pytest.raises(Timeout):
        FileLock(str(tmp_path / "a")).acquire(blocking=False)

    assert nt_open.call_count == 1


@pytest.fixture
def hold_oplock() -> Iterator[Callable[[Path], Callable[[], None]]]:  # pragma: win32 cover
    if sys.platform != "win32":  # pragma: no cover  # only Windows-only tests request it
        pytest.skip("Windows only")
    else:  # the guard narrows ctypes.WinDLL for mypy
        import ctypes
        from ctypes import wintypes

        class Overlapped(ctypes.Structure):
            _fields_ = (
                ("Internal", ctypes.c_void_p),
                ("InternalHigh", ctypes.c_void_p),
                ("Offset", wintypes.DWORD),
                ("OffsetHigh", wintypes.DWORD),
                ("hEvent", wintypes.HANDLE),
            )

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateFileW.restype = kernel32.CreateEventW.restype = wintypes.HANDLE
        kernel32.CreateFileW.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        ]
        kernel32.DeviceIoControl.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.c_void_p,
            ctypes.POINTER(Overlapped),
        ]
        closers: list[Callable[[], None]] = []

        def hold(path: Path) -> Callable[[], None]:
            generic_read, share_all, open_existing, flag_overlapped = 0x80000000, 0x1 | 0x2 | 0x4, 3, 0x40000000
            handle = kernel32.CreateFileW(
                str(path), generic_read, share_all, None, open_existing, flag_overlapped, None
            )
            overlapped = Overlapped(hEvent=kernel32.CreateEventW(None, True, False, None))
            # FSCTL_REQUEST_OPLOCK_LEVEL_1 stays pending while granted; a read handle suffices to make other opens wait.
            assert not kernel32.DeviceIoControl(handle, 0x00090000, None, 0, None, 0, None, ctypes.byref(overlapped))
            assert ctypes.get_last_error() == 997  # ERROR_IO_PENDING
            closed = False

            def close() -> None:
                nonlocal closed
                if closed:
                    return
                closed = True
                kernel32.CloseHandle(handle)
                # The request completes on close and writes overlapped, so wait before freeing it.
                kernel32.WaitForSingleObject(overlapped.hEvent, 5000)
                kernel32.CloseHandle(overlapped.hEvent)

            closers.append(close)
            return close

        yield hold
        for close in closers:
            close()


@pytest.fixture
def oplocked_lock_path(
    request: pytest.FixtureRequest, tmp_path: Path, hold_oplock: Callable[[Path], Callable[[], None]]
) -> Path:  # pragma: win32 cover
    lock_path = tmp_path / "a"
    lock_path.write_text(getattr(request, "param", ""), encoding="utf-8")
    hold_oplock(lock_path)
    return lock_path


@WindowsOnly  # pragma: win32 cover
@pytest.mark.parametrize(
    ("timeout", "blocking"), [pytest.param(0.1, True, id="timeout"), pytest.param(-1, False, id="non-blocking")]
)
def test_windows_oplock_on_lock_file_does_not_outlast_deadline(
    oplocked_lock_path: Path, timeout: float, *, blocking: bool
) -> None:
    started = time.monotonic()
    with pytest.raises(Timeout):
        FileLock(str(oplocked_lock_path), is_singleton=False).acquire(timeout=timeout, blocking=blocking)
    assert time.monotonic() - started < 5


@WindowsOnly  # pragma: win32 cover
def test_windows_delete_pending_is_treated_as_contention(tmp_path: Path, mocker: MockerFixture) -> None:
    mocker.patch("filelock._windows._nt_open", return_value=(0, 0xC0000056))  # STATUS_DELETE_PENDING
    with pytest.raises(Timeout):
        FileLock(str(tmp_path / "a"), timeout=0.2).acquire()


def test_windows_delete_in_progress_is_contention_not_denial(tmp_path: Path) -> None:
    if sys.platform != "win32":  # pragma: win32 no cover
        pytest.skip("windows-only")
    else:  # pragma: win32 cover  # the guard narrows ctypes.windll for mypy
        import ctypes

        target = str(tmp_path / "dp.lock")
        kernel32 = ctypes.windll.kernel32
        delete_access, generic_read, share_all, create_always, delete_on_close = (
            0x10000,
            0x80000000,
            0x1 | 0x2 | 0x4,
            2,
            0x04000000,
        )
        # Open with delete-on-close so the name is marked for deletion but the live handle keeps it around: a fresh
        # open sees the deletion in progress (delete-pending or a sharing violation), which acquire must retry rather
        # than mistake for a permanent PermissionError.
        handle = kernel32.CreateFileW(
            target, delete_access | generic_read, share_all, None, create_always, delete_on_close, None
        )
        assert handle not in {0, ctypes.c_void_p(-1).value}
        try:
            with pytest.raises(Timeout):
                FileLock(target, timeout=0.3).acquire()
        finally:
            kernel32.CloseHandle(handle)


@pytest.mark.skipif(sys.platform == "win32" or not hasattr(os, "O_NOFOLLOW"), reason="needs POSIX O_NOFOLLOW")
@pytest.mark.parametrize("target_exists", [True, False], ids=["existing_target", "dangling_target"])
def test_unix_symlink_lock_file_not_followed(tmp_path: Path, target_exists: bool) -> None:  # noqa: FBT001
    # a symlink planted at the lock path must not make the lock truncate or create the file it points to
    target = tmp_path / "target.txt"
    if target_exists:
        target.write_text("sensitive", encoding="utf-8")
    link = tmp_path / "resource.lock"
    link.symlink_to(target)

    lock = UnixFileLock(link, timeout=0)
    with pytest.raises(OSError) as exc_info:  # noqa: PT011
        lock.acquire()

    assert not isinstance(exc_info.value, Timeout)
    assert exc_info.value.errno in (errno.ELOOP, errno.EMLINK)  # EMLINK is what FreeBSD reports for O_NOFOLLOW
    assert not lock.is_locked
    if target_exists:
        assert target.read_text(encoding="utf-8") == "sensitive"
    else:
        assert not target.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="flock not run on windows")
@pytest.mark.parametrize("mode", [pytest.param(None, id="default-mode"), pytest.param(0o666, id="explicit-mode")])
def test_winner_leaves_existing_file_as_found(tmp_path: Path, mode: int | None) -> None:
    journal = tmp_path / "journal.log"
    journal.write_text("data", encoding="utf-8")
    journal.chmod(0o600)
    # A regular file with one name is indistinguishable from a lock file an earlier holder left.
    lock_path = tmp_path / "resource.lock"
    journal.rename(lock_path)

    with FileLock(lock_path, timeout=0) if mode is None else FileLock(lock_path, timeout=0, mode=mode):
        assert (lock_path.read_text(encoding="utf-8"), S_IMODE(lock_path.stat().st_mode)) == ("data", 0o600)


@pytest.mark.skipif(sys.platform == "win32", reason="flock not run on windows")
def test_creator_that_loses_the_flock_applies_mode(tmp_path: Path, mocker: MockerFixture) -> None:
    lock_path = tmp_path / "resource.lock"
    # A peer may win the flock first, and only the creator may set the mode.
    mocker.patch("filelock._unix.fcntl.flock", side_effect=OSError(EWOULDBLOCK, "Resource temporarily unavailable"))

    initial_umask = os.umask(0o077)
    try:
        with pytest.raises(Timeout):
            FileLock(lock_path, timeout=0, mode=0o666).acquire()
    finally:
        os.umask(initial_umask)

    assert S_IMODE(lock_path.stat().st_mode) == 0o666


@pytest.mark.skipif(sys.platform == "win32", reason="flock not run on windows")
@pytest.mark.parametrize("failing", [pytest.param("fchmod", id="fchmod"), pytest.param("fstat", id="fstat")])
def test_post_open_failure_closes_fd(tmp_path: Path, mocker: MockerFixture, failing: str) -> None:
    mocker.patch(f"os.{failing}", side_effect=OSError(EIO, "Input/output error"))
    open_spy = mocker.spy(os, "open")
    close_spy = mocker.spy(os, "close")

    with pytest.raises(OSError, match="Input/output error"):
        FileLock(tmp_path / "resource.lock", timeout=0, mode=0o644).acquire()

    assert any(call[0] and call[0][0] == open_spy.spy_return for call in close_spy.call_args_list)


@pytest.mark.skipif(sys.platform == "win32", reason="flock not run on windows")
def test_fchmod_enosys_is_not_a_missing_flock(tmp_path: Path, mocker: MockerFixture) -> None:
    mocker.patch("os.fchmod", side_effect=OSError(ENOSYS, "Function not implemented"))
    lock = UnixFileLock(tmp_path / "test.lock", mode=0o644)

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        with pytest.raises(OSError, match="Function not implemented"):
            lock.acquire()

    assert not recorded
    assert not lock.is_locked


def _icacls(path: Path, *args: str) -> bytes:  # pragma: win32 cover
    icacls = Path(os.environ["SYSTEMROOT"], "System32", "icacls.exe")
    return subprocess.run([str(icacls), str(path), *args], capture_output=True, check=True).stdout  # noqa: S603


@pytest.fixture
def inheriting_directory(tmp_path: Path) -> Path:  # pragma: win32 cover
    # A directory whose ACL has no inheritable entry hands a new file the token's default DACL, which icacls cannot
    # tell from an explicit one, so grant Users an inheritable entry for the file to show as (I).
    directory = tmp_path / "inheriting"
    directory.mkdir()
    _icacls(directory, "/grant", "*S-1-5-32-545:(OI)(CI)(RX)")
    return directory


@WindowsOnly
@pytest.mark.parametrize(
    ("mode", "inherits"),
    [
        pytest.param(None, True, id="unset"),
        pytest.param(0o644, True, id="others-read"),
        pytest.param(0o666, True, id="others-write"),
        pytest.param(0o600, False, id="owner-only"),
    ],
)
def test_windows_owner_only_mode_keeps_out_the_directory_acl(
    inheriting_directory: Path,
    mode: int | None,
    *,
    inherits: bool,
) -> None:
    lock_path = inheriting_directory / "a"
    with FileLock(str(lock_path)) if mode is None else FileLock(str(lock_path), mode=mode):
        acl = _icacls(lock_path)
    assert (b"(I)" in acl) is inherits  # icacls marks inherited entries with (I) in every display language


def _foreign_sticky_tmp() -> bool:
    if sys.platform == "win32":
        return False
    tmp = Path("/tmp").stat()  # noqa: S108  # the shared sticky directory is the subject
    return bool(tmp.st_mode & S_ISVTX) and tmp.st_uid != os.geteuid()


@pytest.mark.skipif(
    not _foreign_sticky_tmp(),
    reason="a node of another account is refused only under a sticky parent this account does not own",
)
def test_lock_file_of_another_account_under_sticky_parent_is_refused(mocker: MockerFixture) -> None:
    # /tmp itself, where every account can create names, rather than this test's own directory.
    lock_path = Path("/tmp", f"filelock-{uuid4().hex}.lock")  # noqa: S108  # the subject
    try:
        # Its owner could unlink it during the hold, letting a second process lock a new file at the same path.
        lock_path.touch()
        if sys.platform != "win32":  # pragma: no branch  # skipped there; narrows os.geteuid for the type checker
            # The file this process created then looks, to the lock, like one another account created first.
            mocker.patch("filelock._unix.os.geteuid", autospec=True, return_value=os.geteuid() + 1)
        lock = FileLock(str(lock_path), timeout=0)

        with pytest.raises(PermissionError, match="not to this process's account") as raised:
            lock.acquire()
        assert (raised.value.filename, lock.is_locked, lock_path.exists()) == (str(lock_path), False, True)
    finally:
        if lock_path.exists():
            lock_path.unlink()


@pytest.fixture
def sticky_dir_with_mapped_owner(tmp_path: Path, mocker: MockerFixture) -> Path:  # pragma: linux cover
    tmp_path.chmod(0o1700)
    mocker.patch("filelock._unix._linux_owner_probe", autospec=True, return_value=None)
    sysctl = tmp_path / "overflowuid"
    if sys.platform != "win32":  # pragma: no branch  # skipped there; narrows os.geteuid for the type checker
        sysctl.write_text(str(os.geteuid()), encoding="ascii")
    proc = tmp_path / "proc"
    proc.mkdir()
    (proc / "uid_map").write_bytes(b"0 0 4294967295")
    (proc / "mountinfo").write_bytes(b"18 4 0:3 / /tmp rw - tmpfs tmpfs rw")
    read_bytes = Path.read_bytes

    def read_fd_info(path: Path) -> bytes:
        if path.parent == proc / "fdinfo":
            os.fstat(int(path.name))
            return b"mnt_id:\t18"
        return read_bytes(path)

    mocker.patch.object(Path, "read_bytes", autospec=True, side_effect=read_fd_info)
    paths = {"/proc/thread-self": proc, "/proc/sys/kernel/overflowuid": sysctl}
    mocker.patch("filelock._unix.Path", autospec=True, side_effect=lambda name: paths.get(name, Path(name)))
    return tmp_path


@pytest.mark.skipif(sys.platform not in {"linux", "android"}, reason="ownership proof uses Linux procfs")
@pytest.mark.parametrize("lock_type", [pytest.param(UnixFileLock, id="flock")])
def test_lock_with_mapped_overflow_uid(  # pragma: linux cover
    lock_type: type[BaseFileLock], sticky_dir_with_mapped_owner: Path
) -> None:
    lock = lock_type(sticky_dir_with_mapped_owner / "marker", timeout=0)
    with lock:
        assert lock.is_locked


@pytest.mark.skipif(sys.platform not in {"linux", "android"}, reason="overflowuid is a Linux kernel setting")
@pytest.mark.parametrize(
    ("overflowuid", "expected"),
    [
        pytest.param("65534", 65534, id="ambiguous"),
        pytest.param("65535", None, id="distinct"),
        pytest.param("invalid", 65534, id="invalid"),
    ],
)
def test_foreign_owner_refuses_ambiguous_uid(  # pragma: linux cover
    mocker: MockerFixture, overflowuid: str, expected: int | None
) -> None:
    mocker.patch("filelock._unix.os.geteuid", autospec=True, return_value=65534)
    mocker.patch.object(Path, "read_text", autospec=True, return_value=overflowuid)
    owner = os.stat_result((S_IFDIR | 0o755, 0, 0, 0, 65534, 0, 0, 0, 0, 0))
    parent = os.stat_result((S_IFDIR | 0o1777, 0, 0, 0, 0, 0, 0, 0, 0, 0))

    if sys.platform != "win32":  # pragma: no branch  # skipped there; narrows _unix for the type checker
        assert _unix._foreign_owner(owner, parent) == expected


@pytest.mark.skipif(sys.platform not in {"linux", "android"}, reason="overflowuid is a Linux kernel setting")
def test_foreign_owner_refuses_uid_when_overflowuid_is_unreadable(  # pragma: linux cover
    mocker: MockerFixture,
) -> None:
    mocker.patch("filelock._unix.os.geteuid", autospec=True, return_value=65534)
    mocker.patch.object(Path, "read_text", autospec=True, side_effect=OSError("unreadable"))
    owner = os.stat_result((S_IFDIR | 0o755, 0, 0, 0, 65534, 0, 0, 0, 0, 0))
    parent = os.stat_result((S_IFDIR | 0o1777, 0, 0, 0, 0, 0, 0, 0, 0, 0))

    if sys.platform != "win32":  # pragma: no branch  # skipped there; narrows _unix for the type checker
        assert _unix._foreign_owner(owner, parent) == 65534


@pytest.mark.skipif(sys.platform not in {"linux", "android"}, reason="mount IDs and UID maps are Linux procfs files")
@pytest.mark.parametrize(
    ("uid_map", "fdinfo", "mountinfo", "allow"),
    [
        pytest.param(b"0 0 4294967295", b"mnt_id:\t18", b"18 4 0:3 / /tmp rw - tmpfs tmpfs rw", True, id="mapped"),
        pytest.param(
            b"0 0 4294967295", b"mnt_id:\t18", b"18 4 0:3 / /tmp rw - overlay overlay rw", False, id="overlay"
        ),
        pytest.param(b"0 0 65535", b"mnt_id:\t18", b"18 4 0:3 / /tmp rw - tmpfs tmpfs rw", False, id="partial"),
        pytest.param(
            b"0 0 4294967295", b"mnt_id:\t18", b"18 4 0:3 / /tmp rw,idmapped - tmpfs tmpfs rw", False, id="idmapped"
        ),
        pytest.param(b"0 0 4294967295", b"mnt_id:\t18", b"19 4 0:3 / /tmp rw - tmpfs tmpfs rw", False, id="detached"),
        pytest.param(b"0 0 4294967295", b"pos:\t0", b"", False, id="no-mount-id"),
    ],
)
def test_open_file_with_unknown_overflow_uid(  # pragma: linux cover
    tmp_path: Path, mocker: MockerFixture, uid_map: bytes, fdinfo: bytes, mountinfo: bytes, allow: bool
) -> None:
    mocker.patch("filelock._unix._linux_owner_probe", autospec=True, return_value=None)
    proc = tmp_path / "thread-self"
    (proc / "fdinfo").mkdir(parents=True)
    (proc / "uid_map").write_bytes(uid_map)
    (proc / "mountinfo").write_bytes(mountinfo)
    paths = {"/proc/thread-self": proc, "/proc/sys/kernel/overflowuid": tmp_path / "missing"}
    mocker.patch("filelock._unix.Path", autospec=True, side_effect=paths.__getitem__)
    tmp_path.chmod(0o1700)
    with (tmp_path / "lock").open("xb") as marker:
        fd = marker.fileno()
        (proc / "fdinfo" / str(fd)).write_bytes(fdinfo)
        owner = os.fstat(fd)
        if sys.platform != "win32":  # pragma: no branch  # skipped there; narrows _unix for the type checker
            assert (_unix._foreign_owner(owner, tmp_path.stat(), fd=fd) is None) is allow


@pytest.fixture
def sticky_fd(tmp_path: Path) -> Iterator[int]:  # pragma: linux cover
    tmp_path.chmod(0o1700)
    with (tmp_path / "marker").open("xb") as marker:
        yield marker.fileno()


@pytest.fixture
def reported_owner(  # pragma: linux cover
    sticky_fd: int, tmp_path: Path, mocker: MockerFixture
) -> Callable[[], int | None]:
    if sys.platform == "win32":  # pragma: win32 cover  # skipped there; narrows _unix for the type checker
        pytest.skip("descriptor ownership is a Linux check")
    else:
        # Each test changes the native bindings, which production looks up once.
        mocker.patch.object(_unix, "_linux_owner_probe", new=_unix._linux_owner_probe.__wrapped__)
        mocker.patch.object(Path, "read_text", autospec=True, side_effect=FileNotFoundError)
        mocker.patch.object(Path, "read_bytes", autospec=True, side_effect=FileNotFoundError)
        return partial(_unix._foreign_owner, os.fstat(sticky_fd), tmp_path.stat(), fd=sticky_fd)


@pytest.fixture
def local_filesystem(mocker: MockerFixture, fs_type: int | bytes, capability: int) -> None:  # pragma: linux cover
    ctypes_mod = pytest.importorskip("ctypes")
    libc = ctypes_mod.CDLL(None)
    if isinstance(fs_type, bytes):
        mocker.patch.object(sys, "byteorder", new="big")
        mocker.patch("platform.machine", autospec=True, return_value="s390x")
        header = fs_type
    else:
        mocker.patch.object(sys, "byteorder", new="little")
        header = fs_type.to_bytes(8, "little")

    def statfs(_fd: int, info: ctypes.Array[ctypes.c_long]) -> int:
        ctypes_mod.memmove(info, header, len(header))
        return 0

    def capget(_version: ctypes.Array[ctypes.c_uint32], caps: ctypes.Array[ctypes.c_uint32]) -> int:
        caps[0] = capability
        return 0

    mocker.patch.object(libc, "fstatfs", new=mocker.create_autospec(statfs, side_effect=statfs))
    mocker.patch.object(libc, "capget", new=mocker.create_autospec(capget, side_effect=capget))
    mocker.patch.object(ctypes_mod, "CDLL", autospec=True, return_value=libc)


@pytest.mark.skipif(sys.platform != "linux", reason="O_NOATIME is a Linux ownership check")
@pytest.mark.parametrize(
    ("fs_type", "capability", "allowed"),
    [
        pytest.param(0x01021994, 0, True, id="local"),
        pytest.param(0x794C7630, 0, True, id="overlay"),
        pytest.param(bytes.fromhex("794c7630 00001000"), 0, True, id="s390x-overlay"),
        pytest.param(bytes.fromhex("65735546 01021994"), 0, False, id="s390x-unsupported"),
        pytest.param(0x65735546, 0, False, id="fuse"),
        pytest.param(0x6969, 0, False, id="nfs"),
        pytest.param(0x01021994, 1 << 3, False, id="privileged"),
    ],
)
@pytest.mark.usefixtures("local_filesystem")
def test_descriptor_ownership_preserves_flags(  # pragma: linux cover
    sticky_fd: int, reported_owner: Callable[[], int | None], allowed: bool
) -> None:
    fcntl = pytest.importorskip("ctypes").CDLL(None).fcntl
    before = fcntl(sticky_fd, 3)
    assert (reported_owner() is None, fcntl(sticky_fd, 3)) == (allowed, before)


@pytest.mark.skipif(sys.platform != "linux", reason="O_NOATIME is a Linux ownership check")
@pytest.mark.parametrize(("fs_type", "capability"), [(0x01021994, 0)])
@pytest.mark.parametrize(
    "responses",
    [
        pytest.param([getattr(os, "O_NOATIME", 0)], id="already-set"),
        pytest.param([0, -1], id="permission-denied"),
    ],
)
@pytest.mark.usefixtures("local_filesystem")
def test_descriptor_ownership_needs_a_new_permission_check(  # pragma: linux cover
    mocker: MockerFixture, sticky_fd: int, reported_owner: Callable[[], int | None], responses: list[int]
) -> None:
    mocker.patch.object(pytest.importorskip("ctypes").CDLL(None), "fcntl", autospec=True, side_effect=responses)
    assert reported_owner() == os.fstat(sticky_fd).st_uid


@pytest.mark.skipif(sys.platform != "linux", reason="O_NOATIME is a Linux ownership check")
@pytest.mark.parametrize(("fs_type", "capability"), [(0x01021994, 0)])
@pytest.mark.usefixtures("local_filesystem")
def test_descriptor_ownership_propagates_a_flag_restore_error(  # pragma: linux cover
    mocker: MockerFixture, reported_owner: Callable[[], int | None]
) -> None:
    ctypes_mod = pytest.importorskip("ctypes")
    mocker.patch.object(ctypes_mod.CDLL(None), "fcntl", autospec=True, side_effect=[0, 0, -1])
    mocker.patch.object(ctypes_mod, "get_errno", autospec=True, return_value=EIO)
    with pytest.raises(OSError, match=os.strerror(EIO)):
        reported_owner()


@pytest.fixture(params=["ctypes", "dynamic-loader", "O_NOATIME", "capget"])
def unavailable_owner_check(request: pytest.FixtureRequest, mocker: MockerFixture) -> None:  # pragma: linux cover
    if request.param == "ctypes":
        mocker.patch.dict(sys.modules, {"ctypes": None})
    elif request.param == "dynamic-loader":
        mocker.patch("ctypes.CDLL", autospec=True, side_effect=OSError("dynamic loading unavailable"))
    elif request.param == "O_NOATIME":
        mocker.patch.object(os, "O_NOATIME", new=0)
    else:
        mocker.patch("ctypes.CDLL", autospec=True, return_value=SimpleNamespace(fstatfs=None, fcntl=None))


@pytest.mark.skipif(sys.platform != "linux", reason="O_NOATIME is a Linux ownership check")
@pytest.mark.usefixtures("unavailable_owner_check")
def test_ownership_without_native_bindings(  # pragma: linux cover
    sticky_fd: int, reported_owner: Callable[[], int | None]
) -> None:
    assert reported_owner() == os.fstat(sticky_fd).st_uid
