#!/usr/bin/env python3
"""Wisp's sandbox: runs one program with no network, reading and writing only what it is given.

Usage (Wisp's tools run it; it isn't for chats):
  python3 -I wisp-sandbox-20261218.py [--read PATH]... [--read-exec PATH]... [--write PATH]...
      [--cpu-s N] [--as-mb N] [--data-mb N] [--fsize-mb N] [--nofile N] -- /absolute/program [ARGS...]

Wisp's tools open pictures, PDFs and downloaded files with programs (Pillow, pdftotext, REA) whose readers have had
bugs before, and a file made to hit such a bug could take over the program reading it. So each of those programs runs
in here, where all it can reach is this:

- No network at all. seccomp refuses socket() for every family, and connect, bind, listen and accept: no TCP, UDP,
  raw sockets or netlink, and no Unix sockets either, such as the desktop's message bus (D-Bus) or systemd's, whose
  services could start programs outside. The only sockets left are connected pairs of stream sockets (socketpair),
  which programs use to talk to their own helpers. Landlock refuses TCP connections and binds too.
- Files (Landlock): it reads the system's programs and libraries (/usr, /etc) and the --read paths, runs programs only
  from /usr and the --read-exec paths, and writes only inside the --write paths. Everything else is refused, the home
  folder first: keys, logs, chats and the gate's files. A --read, --read-exec or --write path that is a symbolic link
  is refused, so a link can't hand out what it points to.
- Other programs: no signals to programs outside (Landlock), no ptrace, no reading or writing their memory, no
  user namespaces or other namespaces, no new privileges (setuid programs run without them).
- Kernel parts it doesn't need, refused: io_uring (it could make sockets past seccomp), BPF, keyrings, perf events,
  userfaultfd, mounts, kernel modules, file handles, typing into a terminal (TIOCSTI), and sessions or process groups
  of its own, so stopping its group stops everything it started.
- Limits (rlimits): CPU seconds, memory (address space, and data for Node.js), the size of any file it writes (none
  at all unless the tool gives a --fsize-mb), open files, and no core dumps.
- It keeps only stdin, stdout and stderr, runs in its own process group, and dies when the tool that started it does.

When any of it can't be set up (Landlock older than ABI 6, a system that isn't x86_64 Linux, a --read path that isn't
there), it exits 125 and runs nothing: never without the sandbox. run() is what the tools call: it starts this file as
a process of its own, gives the program its stdin, keeps at most so much of its output, and stops the whole group at
the deadline.

By Astra.
"""
import ctypes
import errno
import os
import selectors
import signal
import stat
import subprocess
import sys
import time

HERE = os.path.realpath(__file__)
REFUSED = 125  # the exit code when the sandbox couldn't be set up

# Landlock (linux/landlock.h). Rights the kernel doesn't know are left out by ABI version.
SYS_LANDLOCK_CREATE_RULESET, SYS_LANDLOCK_ADD_RULE, SYS_LANDLOCK_RESTRICT_SELF = 444, 445, 446
LANDLOCK_CREATE_RULESET_VERSION = 1
LANDLOCK_RULE_PATH_BENEATH = 1
FS_EXECUTE, FS_WRITE_FILE, FS_READ_FILE, FS_READ_DIR = 1 << 0, 1 << 1, 1 << 2, 1 << 3
FS_REMOVE_DIR, FS_REMOVE_FILE, FS_MAKE_CHAR, FS_MAKE_DIR = 1 << 4, 1 << 5, 1 << 6, 1 << 7
FS_MAKE_REG, FS_MAKE_SOCK, FS_MAKE_FIFO, FS_MAKE_BLOCK, FS_MAKE_SYM = 1 << 8, 1 << 9, 1 << 10, 1 << 11, 1 << 12
FS_REFER, FS_TRUNCATE, FS_IOCTL_DEV = 1 << 13, 1 << 14, 1 << 15  # ABI 2, 3 and 5
NET_BIND_TCP, NET_CONNECT_TCP = 1 << 0, 1 << 1  # ABI 4
SCOPE_ABSTRACT_UNIX_SOCKET, SCOPE_SIGNAL = 1 << 0, 1 << 1  # ABI 6
MIN_ABI = 6
FILE_RIGHTS = FS_EXECUTE | FS_WRITE_FILE | FS_READ_FILE | FS_TRUNCATE | FS_IOCTL_DEV  # all a rule on a file may hold
READ = FS_READ_FILE | FS_READ_DIR
WRITE = (READ | FS_WRITE_FILE | FS_REMOVE_DIR | FS_REMOVE_FILE | FS_MAKE_DIR | FS_MAKE_REG | FS_MAKE_SYM | FS_REFER
         | FS_TRUNCATE)  # no running what it writes, and no devices, sockets or pipes made on disk

# The system every program needs: its programs and libraries, its settings, and four harmless devices.
SYSTEM_READ_EXEC = ("/usr", "/bin", "/sbin", "/lib", "/lib64")
SYSTEM_READ = ("/etc", "/dev/zero", "/dev/urandom", "/dev/random")
SYSTEM_WRITE_FILES = ("/dev/null",)

# seccomp (linux/seccomp.h, linux/filter.h, linux/audit.h), x86_64 system call numbers.
PR_SET_PDEATHSIG, PR_SET_NO_NEW_PRIVS, PR_SET_SECCOMP, SECCOMP_MODE_FILTER = 1, 38, 22, 2
AUDIT_ARCH_X86_64, X32_SYSCALL_BIT = 0xC000003E, 0x40000000
RET_KILL_PROCESS, RET_ALLOW, RET_ERRNO = 0x80000000, 0x7FFF0000, 0x00050000
LD_W_ABS, JEQ_K, JGE_K, JSET_K, AND_K, RET_K = 0x20, 0x15, 0x35, 0x45, 0x54, 0x06
SYS_IOCTL, SYS_SOCKETPAIR, SYS_CLONE, SYS_CLONE3 = 16, 53, 56, 435
DENIED = {  # name: number; each is refused with EPERM
    "socket": 41, "connect": 42, "accept": 43, "bind": 49, "listen": 50, "accept4": 288,
    "ptrace": 101, "process_vm_readv": 310, "process_vm_writev": 311, "kcmp": 312, "pidfd_getfd": 438,
    "io_uring_setup": 425, "io_uring_enter": 426, "io_uring_register": 427,
    "bpf": 321, "userfaultfd": 323, "perf_event_open": 298, "add_key": 248, "request_key": 249, "keyctl": 250,
    "unshare": 272, "setns": 308, "mount": 165, "umount2": 166, "pivot_root": 155, "chroot": 161,
    "open_tree": 428, "move_mount": 429, "fsopen": 430, "fsconfig": 431, "fsmount": 432, "fspick": 433,
    "mount_setattr": 442, "init_module": 175, "finit_module": 313, "delete_module": 176, "kexec_load": 246,
    "kexec_file_load": 320, "name_to_handle_at": 303, "open_by_handle_at": 304, "fanotify_init": 300,
    "setsid": 112, "setpgid": 109, "acct": 163, "swapon": 167, "swapoff": 168, "reboot": 169, "iopl": 172,
    "ioperm": 173,
}
SOCK_STREAM, SOCK_TYPE_MASK = 1, 0xF
TIOCSTI, TIOCLINUX = 0x5412, 0x541C
CLONE_NEW_ANY = 0x7E020000  # CLONE_NEWNS, NEWCGROUP, NEWUTS, NEWIPC, NEWUSER, NEWPID, NEWNET


class SandboxError(Exception):
    """The program couldn't run in the sandbox, or outran its time or its output. The message says which."""


def _fail(step, why):
    sys.stderr.write(f"wisp-sandbox: {step}: {why}\n")
    sys.stderr.flush()
    os._exit(REFUSED)


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64),
                ("scoped", ctypes.c_uint64)]


class _PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


class _SockFilter(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint16), ("jt", ctypes.c_uint8), ("jf", ctypes.c_uint8), ("k", ctypes.c_uint32)]


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(_SockFilter))]


def _libc():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    libc.prctl.restype = ctypes.c_int
    return libc


def _syscall(libc, number, *args):
    """A system call with every argument passed as a full 64-bit word (glibc's syscall() reads them as long)."""
    words = [a if isinstance(a, ctypes._SimpleCData) or not isinstance(a, int) else ctypes.c_long(a) for a in args]
    result = libc.syscall(ctypes.c_long(number), *words)
    if result < 0:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
    return result


def _prctl(libc, option, *args):
    words = [ctypes.c_ulong(a) if isinstance(a, int) else a for a in args] + [ctypes.c_ulong(0)] * (4 - len(args))
    if libc.prctl(ctypes.c_int(option), *words) != 0:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))


def landlock_abi(libc=None):
    """Landlock's ABI version on this kernel, or 0 when it has none (or it is switched off)."""
    try:
        return _syscall(libc or _libc(), SYS_LANDLOCK_CREATE_RULESET, ctypes.c_void_p(None), 0,
                        LANDLOCK_CREATE_RULESET_VERSION)
    except OSError:
        return 0


def _fs_rights(abi):
    rights = (1 << 13) - 1  # EXECUTE through MAKE_SYM: ABI 1
    if abi >= 2:
        rights |= FS_REFER
    if abi >= 3:
        rights |= FS_TRUNCATE
    if abi >= 5:
        rights |= FS_IOCTL_DEV
    return rights


def _landlock(libc, rules):
    """Allows only rules ([(path, rights, follow)]) on files, no TCP, no signals or abstract sockets outside. A rule
    with follow False is refused when its path is a symbolic link, so a link can't hand out what it points to."""
    abi = landlock_abi(libc)
    if abi < MIN_ABI:
        raise OSError(errno.ENOSYS, f"Landlock ABI {abi}; the sandbox needs {MIN_ABI} or newer")
    handled = _fs_rights(abi)
    attr = _RulesetAttr(handled, NET_BIND_TCP | NET_CONNECT_TCP, SCOPE_ABSTRACT_UNIX_SOCKET | SCOPE_SIGNAL)
    ruleset = _syscall(libc, SYS_LANDLOCK_CREATE_RULESET, ctypes.byref(attr), ctypes.sizeof(attr), 0)
    try:
        for path, rights, follow in rules:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC | (0 if follow else os.O_NOFOLLOW))
            try:
                mode = os.fstat(fd).st_mode
                if stat.S_ISLNK(mode):
                    raise OSError(errno.ELOOP, f"{path} is a symbolic link")
                if not stat.S_ISDIR(mode):
                    rights &= FILE_RIGHTS
                rule = _PathBeneath(rights & handled, fd)
                _syscall(libc, SYS_LANDLOCK_ADD_RULE, ruleset, LANDLOCK_RULE_PATH_BENEATH, ctypes.byref(rule), 0)
            finally:
                os.close(fd)
        _syscall(libc, SYS_LANDLOCK_RESTRICT_SELF, ruleset, 0)
    finally:
        os.close(ruleset)


def _assemble(lines):
    """Classic BPF from (label, code, k, jt, jf) lines; jt and jf are 0 (the next line) or a later line's label."""
    where = {line[0]: i for i, line in enumerate(lines) if line[0]}
    out = []
    for i, (_, code, k, jt, jf) in enumerate(lines):
        jumps = []
        for target in (jt, jf):
            hop = where[target] - i - 1 if isinstance(target, str) else target
            if not 0 <= hop <= 255:
                raise ValueError("a jump in the seccomp filter is out of reach")
            jumps.append(hop)
        out.append((code, jumps[0], jumps[1], k))
    return out


def seccomp_program():
    """The filter as (code, jt, jf, k) tuples: x86_64 only, the DENIED calls refused, sockets only as stream pairs,
    clone without new namespaces (clone3 answers "not here", so programs use clone), no TIOCSTI or TIOCLINUX."""
    lines = [(None, LD_W_ABS, 4, 0, 0),  # seccomp_data.arch
             (None, JEQ_K, AUDIT_ARCH_X86_64, 0, "kill"),
             (None, LD_W_ABS, 0, 0, 0),  # seccomp_data.nr
             (None, JGE_K, X32_SYSCALL_BIT, "kill", 0)]
    lines += [(None, JEQ_K, number, "deny", 0) for number in sorted(DENIED.values())]
    lines += [(None, JEQ_K, SYS_CLONE3, "nosys", 0),
              (None, JEQ_K, SYS_CLONE, "clone", 0),
              (None, JEQ_K, SYS_SOCKETPAIR, "pair", 0),
              (None, JEQ_K, SYS_IOCTL, "ioctl", 0),
              (None, RET_K, RET_ALLOW, 0, 0),
              ("clone", LD_W_ABS, 16, 0, 0),  # args[0], its low half: the flags
              (None, JSET_K, CLONE_NEW_ANY, "deny", "allow"),
              ("pair", LD_W_ABS, 24, 0, 0),  # args[1], its low half: the socket type and its flags
              (None, AND_K, SOCK_TYPE_MASK, 0, 0),
              (None, JEQ_K, SOCK_STREAM, "allow", "deny"),
              ("ioctl", LD_W_ABS, 24, 0, 0),  # args[1], its low half: the request (the kernel reads 32 bits)
              (None, JEQ_K, TIOCSTI, "deny", 0),
              (None, JEQ_K, TIOCLINUX, "deny", "allow"),
              ("allow", RET_K, RET_ALLOW, 0, 0),
              ("deny", RET_K, RET_ERRNO | errno.EPERM, 0, 0),
              ("nosys", RET_K, RET_ERRNO | errno.ENOSYS, 0, 0),
              ("kill", RET_K, RET_KILL_PROCESS, 0, 0)]
    return _assemble(lines)


def _seccomp(libc):
    program = seccomp_program()
    filters = (_SockFilter * len(program))(*[_SockFilter(code, jt, jf, k) for code, jt, jf, k in program])
    fprog = _SockFprog(len(program), filters)
    _prctl(libc, PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.cast(ctypes.byref(fprog), ctypes.c_void_p).value)


def _parse(argv):
    spec = {"read": [], "read_exec": [], "write": [], "cpu_s": 15, "as_mb": 2048, "data_mb": 0, "fsize_mb": 0,
            "nofile": 64}
    i = 0
    while i < len(argv):
        flag = argv[i]
        if flag == "--":
            return spec, argv[i + 1:]
        if i + 1 >= len(argv):
            raise ValueError(f"{flag} needs a value")
        value = argv[i + 1]
        key = flag[2:].replace("-", "_")
        if key in ("read", "read_exec", "write"):
            spec[key].append(value)
        elif key in ("cpu_s", "as_mb", "data_mb", "fsize_mb", "nofile"):
            spec[key] = int(value)
            if spec[key] < 0:
                raise ValueError(f"{flag} can't be below 0")
        else:
            raise ValueError(f"unknown option {flag}")
        i += 2
    raise ValueError("no program after --")


def main(argv):
    """Sets everything up in this process, then becomes the program. Never returns."""
    try:
        spec, program = _parse(argv)
        if not program or not os.path.isabs(program[0]):
            raise ValueError("the program must be given by its full path")
    except ValueError as why:
        _fail("arguments", why)
    if not sys.platform.startswith("linux") or os.uname().machine != "x86_64":
        _fail("system", "the sandbox runs only on x86_64 Linux")
    rules = []  # (path, rights, whether a symbolic link is followed: only for the system's own paths)
    for path in SYSTEM_READ_EXEC:
        if os.path.exists(path):
            rules.append((path, READ | FS_EXECUTE, True))
    for path in SYSTEM_READ:
        if os.path.exists(path):
            rules.append((path, READ, True))
    for path in SYSTEM_WRITE_FILES:
        rules.append((path, FS_READ_FILE | FS_WRITE_FILE, True))
    for key, rights in (("read", READ), ("read_exec", READ | FS_EXECUTE), ("write", WRITE)):
        for path in spec[key]:
            if not os.path.isabs(path) or not os.path.lexists(path):
                _fail("files", f"{path} isn't there (every --{key.replace('_', '-')} path must be)")
            rules.append((path, rights, False))
    try:
        import resource  # Unix only; the tools import this file on any system, for run() and the filter's shape
        os.umask(0o077)
        os.closerange(3, 65536)
        libc = _libc()
        _prctl(libc, PR_SET_PDEATHSIG, signal.SIGKILL)
        if os.getppid() == 1:  # the tool that started this is already gone
            _fail("start", "the tool that started it has stopped")
        limits = [(resource.RLIMIT_CORE, 0), (resource.RLIMIT_NOFILE, spec["nofile"] or 64)]
        if spec["cpu_s"]:
            resource.setrlimit(resource.RLIMIT_CPU, (spec["cpu_s"], spec["cpu_s"] + 1))
        if spec["as_mb"]:
            limits.append((resource.RLIMIT_AS, spec["as_mb"] << 20))
        if spec["data_mb"]:
            limits.append((resource.RLIMIT_DATA, spec["data_mb"] << 20))
        limits.append((resource.RLIMIT_FSIZE, spec["fsize_mb"] << 20))  # 0, the default, lets no file grow at all
        for which, value in limits:
            resource.setrlimit(which, (value, value))
        _prctl(libc, PR_SET_NO_NEW_PRIVS, 1)
    except (OSError, ValueError) as why:
        _fail("limits", why)
    try:
        _landlock(libc, rules)
    except OSError as why:
        _fail("landlock", why)
    try:
        _seccomp(libc)
    except (OSError, ValueError) as why:
        _fail("seccomp", why)
    try:
        os.execve(program[0], program, dict(os.environ))
    except OSError as why:
        _fail("start", f"{program[0]}: {why.strerror}")


def _kill_group(pgid):
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def run(argv, data=b"", *, read=(), read_exec=(), write=(), seconds=20.0, cpu_s=15, as_mb=2048, data_mb=0,
        fsize_mb=0, nofile=64, env=None, max_out=8_000_000, max_err=20_000):
    """Runs argv (a full program path first) in the sandbox with data on its stdin, and returns (exit code, stdout,
    stderr as text). Raises SandboxError when the sandbox couldn't be set up, when the program wrote more than
    max_out bytes, or when it ran past seconds; its whole process group is stopped then, and after it exits too."""
    cmd = [sys.executable, "-I", HERE]
    for flag, paths in (("--read", read), ("--read-exec", read_exec), ("--write", write)):
        for path in paths:
            cmd += [flag, path]
    cmd += ["--cpu-s", str(cpu_s), "--as-mb", str(as_mb), "--data-mb", str(data_mb), "--fsize-mb", str(fsize_mb),
            "--nofile", str(nofile), "--", *argv]
    environment = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": "/nonexistent"}
    environment.update(env or {})
    deadline = time.monotonic() + seconds
    selector = selectors.DefaultSelector()  # first: nothing that can fail comes between the start and the block below
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                env=environment, close_fds=True, start_new_session=True)
    except BaseException:
        selector.close()
        raise
    out, err, problem, pidfd = bytearray(), bytearray(), None, None
    try:
        pidfd = os.pidfd_open(proc.pid)  # readable once the program has ended; it isn't reaped until proc.wait()
        selector.register(pidfd, selectors.EVENT_READ)
        view, sent = memoryview(data), 0
        if data:
            os.set_blocking(proc.stdin.fileno(), False)
            selector.register(proc.stdin, selectors.EVENT_WRITE)
        else:
            proc.stdin.close()
        selector.register(proc.stdout, selectors.EVENT_READ)
        selector.register(proc.stderr, selectors.EVENT_READ)
        while selector.get_map() and problem is None:
            left = deadline - time.monotonic()
            if left <= 0:
                problem = f"it ran past {seconds:g} seconds"
                break
            for key, _ in selector.select(left):
                pipe = key.fileobj
                if pipe == pidfd:
                    # It ended. Not reaped yet, so its group id is still its own: stop whatever it left running,
                    # which closes the pipes those programs held, and read what is left in them.
                    selector.unregister(pidfd)
                    _kill_group(proc.pid)
                    continue
                if pipe is proc.stdin:
                    try:
                        sent += os.write(pipe.fileno(), view[sent:sent + 65536])
                    except (BrokenPipeError, BlockingIOError) as why:
                        if isinstance(why, BlockingIOError):
                            continue
                        sent = len(data)  # it stopped reading: the rest isn't wanted
                    if sent >= len(data):
                        selector.unregister(pipe)
                        pipe.close()
                    continue
                chunk = os.read(pipe.fileno(), 65536)
                if not chunk:
                    selector.unregister(pipe)
                    pipe.close()
                    continue
                if pipe is proc.stdout:
                    out += chunk
                    if len(out) > max_out:
                        problem = f"it wrote more than {max_out:,} bytes"
                        break
                elif len(err) < max_err:
                    err += chunk[:max_err - len(err)]
    finally:
        _kill_group(proc.pid)  # the program and anything it started; it can't leave its group
        selector.close()
        if pidfd is not None:
            os.close(pidfd)
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            try:
                pipe.close()
            except OSError:
                pass
        proc.wait()
    message = err.decode("utf-8", "replace")
    if problem:
        raise SandboxError(problem)
    if proc.returncode == REFUSED and message.startswith("wisp-sandbox:"):
        raise SandboxError("the sandbox couldn't be set up (" + message.strip().splitlines()[0][14:300] + ")")
    return proc.returncode, bytes(out), message


if __name__ == "__main__":
    main(sys.argv[1:])
