from __future__ import annotations

import os
import sys
from contextlib import suppress
from errno import EACCES, ENOENT
from functools import lru_cache
from pathlib import Path
from typing import cast

from ._api import BaseFileLock
from ._util import ensure_directory_exists, raise_on_not_writable_file

if sys.platform == "win32":  # pragma: win32 cover
    import ctypes
    import msvcrt
    from ctypes import wintypes

    _GENERIC_READ = 0x80000000
    _GENERIC_WRITE = 0x40000000
    _SYNCHRONIZE = 0x00100000
    _FILE_SHARE_READ_WRITE = 0x00000001 | 0x00000002  # read | write; matches os.open (_SH_DENYNO), no delete
    _FILE_OPEN_IF = 3  # open the file if it exists, create it otherwise; the NtCreateFile OPEN_ALWAYS
    _FILE_ATTRIBUTE_READONLY = 0x00000001
    _FILE_ATTRIBUTE_NORMAL = 0x00000080
    _FILE_ATTRIBUTE_REPARSE_POINT = 0x00000400
    # CreateOptions: keep the handle synchronous (the CRT and msvcrt.locking rely on a maintained file position),
    # refuse a directory, return at once instead of waiting for an oplock holder to answer the break, and open a
    # reparse point rather than following it so the check below acts on the link itself.
    _FILE_SYNCHRONOUS_IO_NONALERT = 0x00000020
    _FILE_NON_DIRECTORY_FILE = 0x00000040
    _FILE_COMPLETE_IF_OPLOCKED = 0x00000100
    _FILE_OPEN_REPARSE_POINT = 0x00200000
    _CREATE_OPTIONS = (
        _FILE_SYNCHRONOUS_IO_NONALERT | _FILE_NON_DIRECTORY_FILE | _FILE_COMPLETE_IF_OPLOCKED | _FILE_OPEN_REPARSE_POINT
    )
    _OBJ_CASE_INSENSITIVE = 0x00000040  # Win32 name lookups are case-insensitive
    _OWNER_WRITE = 0o200
    _GROUP_AND_OTHERS = 0o077
    # The DACL os.mkdir(mode=0o700) applies, minus the directory-only inheritance flags: protected (P), so the
    # directory's inheritable entries stay out, with full access (FA) for SYSTEM, Administrators and the owner.
    _OWNER_ONLY_SDDL = "D:P(A;;FA;;;SY)(A;;FA;;;BA)(A;;FA;;;OW)"
    _SDDL_REVISION_1 = 1

    # NtCreateFile returns the raw NTSTATUS as its value, where CreateFileW hides an oplock break behind a wait for its
    # holder and reports any other status as the Win32 error RtlNtStatusToDosError maps it to.
    _STATUS_SUCCESS = 0x00000000
    # A success code that comes with a handle: another handle's oplock is breaking and its holder has not answered yet.
    _STATUS_OPLOCK_BREAK_IN_PROGRESS = 0x00000108
    _STATUS_OBJECT_NAME_NOT_FOUND = 0xC0000034
    _STATUS_OBJECT_PATH_NOT_FOUND = 0xC000003A
    _ERROR_ACCESS_DENIED = 5
    _ERROR_SHARING_VIOLATION = 32

    _ntdll = ctypes.WinDLL("ntdll")

    class _UNICODE_STRING(ctypes.Structure):  # noqa: N801  # mirrors the Win32 struct name
        _fields_ = (
            ("Length", wintypes.USHORT),  # byte length, not character count
            ("MaximumLength", wintypes.USHORT),
            ("Buffer", wintypes.LPWSTR),
        )

    class _OBJECT_ATTRIBUTES(ctypes.Structure):  # noqa: N801  # mirrors the Win32 struct name
        _fields_ = (
            ("Length", wintypes.ULONG),
            ("RootDirectory", wintypes.HANDLE),
            ("ObjectName", ctypes.POINTER(_UNICODE_STRING)),
            ("Attributes", wintypes.ULONG),
            ("SecurityDescriptor", ctypes.c_void_p),
            ("SecurityQualityOfService", ctypes.c_void_p),
        )

    class _IO_STATUS_BLOCK(ctypes.Structure):  # noqa: N801  # mirrors the Win32 struct name
        _fields_ = (
            ("Status", ctypes.c_void_p),  # a union of NTSTATUS and PVOID, so it is pointer-sized
            ("Information", ctypes.c_void_p),
        )

    _ntdll.NtCreateFile.restype = wintypes.LONG  # NTSTATUS
    _ntdll.NtCreateFile.argtypes = [
        ctypes.POINTER(wintypes.HANDLE),
        wintypes.DWORD,
        ctypes.POINTER(_OBJECT_ATTRIBUTES),
        ctypes.POINTER(_IO_STATUS_BLOCK),
        ctypes.POINTER(ctypes.c_longlong),  # PLARGE_INTEGER AllocationSize
        wintypes.ULONG,
        wintypes.ULONG,
        wintypes.ULONG,
        wintypes.ULONG,
        ctypes.c_void_p,
        wintypes.ULONG,
    ]
    _ntdll.RtlDosPathNameToNtPathName_U_WithStatus.restype = wintypes.LONG  # NTSTATUS
    _ntdll.RtlDosPathNameToNtPathName_U_WithStatus.argtypes = [
        wintypes.LPCWSTR,
        ctypes.POINTER(_UNICODE_STRING),
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    _ntdll.RtlFreeUnicodeString.restype = None
    _ntdll.RtlFreeUnicodeString.argtypes = [ctypes.POINTER(_UNICODE_STRING)]
    _ntdll.RtlNtStatusToDosError.restype = wintypes.ULONG
    _ntdll.RtlNtStatusToDosError.argtypes = [wintypes.LONG]

    _advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    _advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.LPVOID),
        ctypes.POINTER(wintypes.ULONG),
    ]
    _advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.restype = wintypes.BOOL

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL

    class _BY_HANDLE_FILE_INFORMATION(ctypes.Structure):  # noqa: N801  # mirrors the Win32 struct name
        _fields_ = (
            ("dwFileAttributes", wintypes.DWORD),
            ("ftCreationTime", wintypes.FILETIME),
            ("ftLastAccessTime", wintypes.FILETIME),
            ("ftLastWriteTime", wintypes.FILETIME),
            ("dwVolumeSerialNumber", wintypes.DWORD),
            ("nFileSizeHigh", wintypes.DWORD),
            ("nFileSizeLow", wintypes.DWORD),
            ("nNumberOfLinks", wintypes.DWORD),
            ("nFileIndexHigh", wintypes.DWORD),
            ("nFileIndexLow", wintypes.DWORD),
        )

    _kernel32.GetFileInformationByHandle.argtypes = [wintypes.HANDLE, ctypes.POINTER(_BY_HANDLE_FILE_INFORMATION)]
    _kernel32.GetFileInformationByHandle.restype = wintypes.BOOL

    class WindowsFileLock(BaseFileLock):
        """Uses the :func:`msvcrt.locking` function to hard lock the lock file on Windows systems."""

        def _acquire(self) -> None:
            raise_on_not_writable_file(self.lock_file)
            ensure_directory_exists(self.lock_file)
            # The reparse test is bound to the opened handle, so a symlink or junction swapped in cannot defeat it
            # through a check-then-open TOCTOU race.
            fd = _open_non_reparse_fd(self.lock_file, self._context.mode)
            if fd is None:
                return  # access/sharing contention on open; let the retry loop try again
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            except OSError as exception:
                os.close(fd)  # close file first
                if exception.errno != EACCES:  # file is already locked
                    raise
            else:
                self._context.lock_file_fd = fd

        def _release(self) -> None:
            fd = cast("int", self._context.lock_file_fd)
            self._context.lock_file_fd = None
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            os.close(fd)

            with suppress(OSError):  # Probably another instance of the application hat acquired the file lock.
                Path(self.lock_file).unlink()

    def _open_non_reparse_fd(path: str, mode: int) -> int | None:
        """
        Open *path* for locking while refusing reparse points, bound to the handle actually locked.

        The file is opened through ``NtCreateFile`` with ``FILE_OPEN_REPARSE_POINT`` so a symlink or junction planted
        at the path is not followed, and the reparse decision is read from *that* handle via
        ``GetFileInformationByHandle`` rather than from a prior pathname query. Reading the held handle closes the
        check-then-open race: an attacker cannot swap the path between validation and use because both now act on the
        same handle. Share mode omits delete so a peer cannot unlink or rename the file out from under a live holder,
        matching ``os.open``'s ``_SH_DENYNO``.

        ``NtCreateFile`` is used instead of ``CreateFileW`` because, with ``FILE_COMPLETE_IF_OPLOCKED``, it returns at
        once when another handle's oplock has to break, rather than waiting inside the call until that oplock's holder
        answers. No timeout or ``blocking=False`` can end such a wait, so an oplock break still in progress is returned
        as contention without waiting, leaving the caller's retry loop to keep its own deadline.

        The reparse option only guards the final path component; Windows still follows reparse points in intermediate
        directories. This assumes the lock file sits in a lock directory untrusted users cannot modify - a path with
        attacker-controlled parent directories would need component-by-component handle validation.

        :param path: the lock file path.
        :param mode: the permission mode; as ``os.open`` does on Windows, a cleared owner-write bit creates the file
            read-only. A mode without group and other bits creates it with an owner-only DACL (discretionary access
            control list, the Windows permission list); any other mode has no Windows counterpart and leaves the file
            the entries its directory hands down. Both only take effect when the file is created, not when an existing
            one is opened.

        :returns: a file descriptor owning the opened handle, or ``None`` on a sharing violation, a delete-pending
            access denial or an oplock break still in progress, which the caller should treat as contention and retry.

        :raises OSError: if the path resolves to a reparse point, or the open fails for any other reason, raised with
            its real Windows error code rather than masked as contention.

        """
        # Emit the audit event os.open would, so consumers watching "open" still see the path-level open and can veto.
        sys.audit("open", path, None, os.O_RDWR | os.O_CREAT)
        # Same FILE_OPEN_IF open, reparse check and descriptor for every mode; only a file this open creates gets the
        # read-only attribute or the owner-only DACL, an existing one keeps its own.
        handle, status = _nt_open(path, read_only=not mode & _OWNER_WRITE, owner_only=not mode & _GROUP_AND_OTHERS)
        if status == _STATUS_OPLOCK_BREAK_IN_PROGRESS:
            # An oplock holder that has not answered its break yet is contention, not permanent failure: the open does
            # not wait for it, so the caller's retry loop keeps its own deadline.
            return None
        if status != _STATUS_SUCCESS:
            if status in {_STATUS_OBJECT_NAME_NOT_FOUND, _STATUS_OBJECT_PATH_NOT_FOUND}:
                raise FileNotFoundError(ENOENT, os.strerror(ENOENT), path)
            # Classify by the Win32 error the status maps to, the one CreateFileW reports for it.
            winerror = _ntdll.RtlNtStatusToDosError(status)
            if winerror in {_ERROR_SHARING_VIOLATION, _ERROR_ACCESS_DENIED}:
                # Both are contention, not permanent failure. A conflicting share mode reports a sharing violation. A
                # lock file another holder just unlinked lingers in Windows' delete-pending state, where the open
                # returns access-denied until the last handle closes (or file-deleted, which maps to it too, while the
                # removal completes); os.open reports the same case as EACCES and the backend has always retried it.
                # Permanent denials (a read-only file, a directory at the path) are already rejected up front by
                # raise_on_not_writable_file.
                return None
            # Raise the real Windows failure with the pathname. A second os.open() to reshape the exception could
            # observe a swapped path (a fresh TOCTOU) and would mask the true error, so map the captured status
            # directly: winerror selects the right OSError subclass.
            raise OSError(None, ctypes.FormatError(winerror).strip(), path, winerror)

        info = _BY_HANDLE_FILE_INFORMATION()
        if not _kernel32.GetFileInformationByHandle(handle, ctypes.byref(info)):
            err = ctypes.get_last_error()
            _kernel32.CloseHandle(handle)
            raise ctypes.WinError(err)
        if info.dwFileAttributes & _FILE_ATTRIBUTE_REPARSE_POINT:
            _kernel32.CloseHandle(handle)
            msg = f"Lock file is a reparse point (symlink/junction): {path}"
            raise OSError(msg)

        try:
            # O_NOINHERIT mirrors os.open on Windows: the lock fd must not leak into child processes.
            return msvcrt.open_osfhandle(handle, os.O_RDWR | os.O_NOINHERIT)
        except BaseException:  # open_osfhandle audits too; a hook raising anything must not leak the handle
            _kernel32.CloseHandle(handle)
            raise

    def _nt_open(path: str, *, read_only: bool, owner_only: bool) -> tuple[int, int]:
        """
        Open or create *path* for locking through ``NtCreateFile`` and return ``(handle, status)``.

        ``RtlDosPathNameToNtPathName_U_WithStatus`` translates the Win32 path to the NT namespace, handling relative,
        drive, UNC and extended-length path forms as Win32 itself would, and allocates a buffer that
        ``RtlFreeUnicodeString`` releases. The handle is ``0`` unless the status is ``STATUS_SUCCESS``: one that comes
        with ``STATUS_OPLOCK_BREAK_IN_PROGRESS`` is closed here, since the file is not ours until the oplock holder
        answers. Without *owner_only* a file this call creates gets no DACL of its own and inherits its directory's ACL.
        """
        nt_name = _UNICODE_STRING()
        status = _ntdll.RtlDosPathNameToNtPathName_U_WithStatus(path, ctypes.byref(nt_name), None, None) & 0xFFFFFFFF
        if status != _STATUS_SUCCESS:
            return 0, status
        try:
            object_attributes = _OBJECT_ATTRIBUTES()
            object_attributes.Length = ctypes.sizeof(_OBJECT_ATTRIBUTES)
            object_attributes.ObjectName = ctypes.pointer(nt_name)
            object_attributes.Attributes = _OBJ_CASE_INSENSITIVE
            object_attributes.SecurityDescriptor = _owner_only_descriptor() if owner_only else None
            handle = wintypes.HANDLE()
            io_status = _IO_STATUS_BLOCK()
            status = (
                _ntdll.NtCreateFile(
                    ctypes.byref(handle),
                    _GENERIC_READ | _GENERIC_WRITE | _SYNCHRONIZE,
                    ctypes.byref(object_attributes),
                    ctypes.byref(io_status),
                    None,
                    _FILE_ATTRIBUTE_READONLY if read_only else _FILE_ATTRIBUTE_NORMAL,
                    _FILE_SHARE_READ_WRITE,
                    _FILE_OPEN_IF,
                    _CREATE_OPTIONS,
                    None,
                    0,
                )
                & 0xFFFFFFFF
            )
        finally:
            _ntdll.RtlFreeUnicodeString(ctypes.byref(nt_name))
        if status == _STATUS_OPLOCK_BREAK_IN_PROGRESS:
            _kernel32.CloseHandle(handle)
        if status != _STATUS_SUCCESS:
            return 0, status
        return handle.value or 0, status

    @lru_cache(maxsize=None)
    def _owner_only_descriptor() -> int:
        # Converted once and never freed: the open retries every poll interval while it waits for the lock.
        descriptor = wintypes.LPVOID()
        if not _advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
            _OWNER_ONLY_SDDL, _SDDL_REVISION_1, ctypes.byref(descriptor), None
        ):  # pragma: no cover  # a constant string converts
            raise ctypes.WinError(ctypes.get_last_error())
        return cast("int", descriptor.value)

else:  # pragma: win32 no cover

    class WindowsFileLock(BaseFileLock):
        """Uses the :func:`msvcrt.locking` function to hard lock the lock file on Windows systems."""

        def _acquire(self) -> None:
            raise NotImplementedError

        def _release(self) -> None:
            raise NotImplementedError


__all__ = [
    "WindowsFileLock",
]
