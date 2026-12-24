from __future__ import annotations

import os
import platform
import sys
from contextlib import suppress
from errno import EACCES, ENOSYS
from functools import cache
from pathlib import Path
from stat import S_ISVTX
from typing import TYPE_CHECKING, cast

from ._api import BaseFileLock
from ._util import ensure_directory_exists

if TYPE_CHECKING:
    from collections.abc import Callable

#: a flag to indicate if the fcntl API is available
has_fcntl = False
if sys.platform == "win32":  # pragma: win32 cover

    class UnixFileLock(BaseFileLock):
        """Uses the :func:`fcntl.flock` to hard lock the lock file on unix systems."""

        def _acquire(self) -> None:
            raise NotImplementedError

        def _release(self) -> None:
            raise NotImplementedError

else:  # pragma: win32 no cover
    try:
        import fcntl

        _ = (fcntl.flock, fcntl.LOCK_EX, fcntl.LOCK_NB, fcntl.LOCK_UN)
    except (ImportError, AttributeError):
        pass
    else:
        has_fcntl = True

    class UnixFileLock(BaseFileLock):
        """Uses the :func:`fcntl.flock` to hard lock the lock file on unix systems."""

        def _acquire(self) -> None:
            ensure_directory_exists(self.lock_file)
            opened = self._open_lock_file()
            if opened is None:
                return  # unlinked since the create attempt; let the retry loop start over
            fd, created = opened
            if created:
                # Before the flock: a peer may win it first, and only the creator may set the mode. A file that was
                # already at the lock path, such as one renamed or hard-linked there, keeps its permissions.
                try:
                    with suppress(PermissionError):  # This locked is not owned by this UID
                        os.fchmod(fd, self._context.mode)
                except BaseException:
                    os.close(fd)
                    raise
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exception:
                os.close(fd)
                if exception.errno == ENOSYS:  # NotImplemented error
                    msg = "FileSystem does not appear to support flock; use SoftFileLock instead"
                    raise NotImplementedError(msg) from exception
            else:
                try:
                    self._refuse_foreign_owner(fd)
                except BaseException:
                    os.close(fd)
                    raise
                self._context.lock_file_fd = fd

        def _refuse_foreign_owner(self, fd: int) -> None:
            # The owner of a file under a sticky parent may unlink it during the hold. A contender then locks a new
            # inode at the path, and both hold the lock.
            owner = _foreign_owner(os.fstat(fd), Path(self.lock_file).parent.stat(), fd=fd)
            if owner is not None:
                reason = f"lock file belongs to uid {owner}, not to this process's account or the directory's owner"
                raise PermissionError(EACCES, reason, self.lock_file)

        def _open_lock_file(self) -> tuple[int, bool] | None:
            # No O_TRUNC: a contender that loses the flock must not truncate the holder's file, and neither may the
            # winner, since a file renamed or hard-linked to the lock path is indistinguishable from a lock file.
            # O_EXCL tells whether this attempt created the inode: only then does it get the explicit mode.
            open_flags = os.O_RDWR
            o_nofollow = getattr(os, "O_NOFOLLOW", None)
            if o_nofollow is not None:
                open_flags |= o_nofollow
            try:
                return os.open(self.lock_file, open_flags | os.O_CREAT | os.O_EXCL, self._context.mode), True
            except FileExistsError:
                pass
            try:
                return os.open(self.lock_file, open_flags), False
            except FileNotFoundError:
                return None  # unlinked since the create attempt; let the retry loop start over

        def _release(self) -> None:
            # Do not remove the lockfile:
            #   https://github.com/tox-dev/py-filelock/issues/31
            #   https://stackoverflow.com/questions/17708885/flock-removing-locked-file-without-race-condition
            fd = cast("int", self._context.lock_file_fd)
            self._context.lock_file_fd = None
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _foreign_owner(node: os.stat_result, parent: os.stat_result, *, fd: int | None = None) -> int | None:
        # Return the uid that owns *node* when another account controls it under a sticky parent.
        #
        # A lock relies on its file staying in place. The sticky bit (a directory flag that lets only a file's owner
        # remove it) on a parent such as ``/tmp`` stops other accounts from renaming or removing the node. One that
        # this account or the parent's owner owns is therefore safe there.
        #
        # One that another account owns is outside the lock's control: its owner can remove it while the lock is held.
        # Without the sticky bit, any process that can create the node can also remove this account's own one, so a
        # refusal there would change nothing.
        #
        # Linux applies the same rule for ``fs.protected_regular``.
        #
        # :param fd: the descriptor used to stat the node, when the caller still holds it.
        #
        # Unmapped accounts in a Linux user namespace or idmapped mount share one reported uid.
        if parent.st_mode & S_ISVTX:
            owner = node.st_uid
            euid = os.geteuid()
            if owner not in {euid, parent.st_uid}:
                return owner
            if sys.platform in {"linux", "android"}:  # pragma: darwin no cover
                if not _linux_uid_is_unambiguous(owner, fd if owner == euid else None):
                    return owner
        return None

    def _linux_uid_is_unambiguous(owner: int, fd: int | None) -> bool:  # pragma: linux cover
        try:
            if owner != int(Path("/proc/sys/kernel/overflowuid").read_text(encoding="ascii")):
                return True
        except (OSError, ValueError):
            pass  # The configured overflow UID could match any owner in the sysctl's range.
        if fd is None:
            return False
        return ((probe := _linux_owner_probe()) is not None and probe(fd)) or _owner_is_mapped(fd)

    @cache
    def _linux_owner_probe() -> Callable[[int], bool] | None:  # pragma: linux cover
        try:
            import ctypes  # noqa: PLC0415  # only ambiguous Linux UIDs need these calls

            libc = ctypes.CDLL(None, use_errno=True)
        except (ImportError, OSError):
            return None
        noatime = getattr(os, "O_NOATIME", 0)
        if not noatime or not all(hasattr(libc, name) for name in ("fstatfs", "capget", "fcntl")):
            return None
        statfs = libc.fstatfs
        statfs.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_long)]
        libc.fcntl.argtypes = [ctypes.c_int, ctypes.c_int]
        capget = libc.capget
        capget.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]

        # Linux statfs starts with a native word except on s390x, where it starts with a 32-bit int. On little-endian
        # systems all filesystem magic numbers fit in the first four bytes of either layout.
        width = 4 if sys.byteorder == "little" or platform.machine() == "s390x" else ctypes.sizeof(ctypes.c_long)

        def caller_owns_fd(fd: int) -> bool:
            # The buffer includes the unused fields after the filesystem type, whose layout varies by architecture.
            info = (ctypes.c_long * 64)()
            if statfs(fd, info) != 0 or int.from_bytes(ctypes.string_at(info, width), sys.byteorder) not in {
                0x9123683E,  # Btrfs
                0xEF53,  # ext2, ext3, ext4
                0x794C7630,  # OverlayFS
                0x01021994,  # tmpfs
                0x58465342,  # XFS
            }:
                return False
            # capget version 3 returns two sets of effective, permitted and inheritable bits for the calling thread.
            header = (ctypes.c_uint32 * 2)(0x20080522, 0)
            caps = (ctypes.c_uint32 * 6)()
            if capget(header, caps) != 0 or caps[0] & (1 << 3):  # CAP_FOWNER bypasses the owner check.
                return False
            # Linux checks the kernel inode owner when O_NOATIME is first set. These descriptors are private until
            # their ownership check completes. Restore the flags before the lock hands the descriptor to its holder.
            flags = libc.fcntl(fd, 3)  # F_GETFL
            if flags < 0 or flags & noatime or libc.fcntl(fd, 4, ctypes.c_int(flags | noatime)) < 0:
                return False
            if libc.fcntl(fd, 4, ctypes.c_int(flags)) < 0:  # F_SETFL
                raise OSError(error := ctypes.get_errno(), os.strerror(error))
            return True

        return caller_owns_fd

    def _owner_is_mapped(fd: int) -> bool:  # pragma: linux cover
        # A descriptor can outlive its mount's entry in mountinfo. Require its own mount ID before trusting the UID.
        proc = Path("/proc/thread-self")
        try:
            if (proc / "uid_map").read_bytes().split() != [b"0", b"0", b"4294967295"]:
                return False
            mount = next(
                line.split()[1]
                for line in (proc / "fdinfo" / str(fd)).read_bytes().splitlines()
                if line.startswith(b"mnt_id:")
            )
            with (proc / "mountinfo").open("rb") as mounts:
                # A stacked filesystem can report an owner translated by an idmapped backing mount.
                return any(
                    line.startswith(mount + b" ")
                    and b"idmapped" not in line.split(None, 6)[5].split(b",")
                    and line.partition(b" - ")[2].partition(b" ")[0] in {b"btrfs", b"ext4", b"tmpfs", b"xfs"}
                    for line in mounts
                )
        except (OSError, IndexError, StopIteration):
            return False


__all__ = [
    "UnixFileLock",
    "has_fcntl",
]
