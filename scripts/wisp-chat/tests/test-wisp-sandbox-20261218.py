#!/usr/bin/env python3
"""Tests for wisp-sandbox-20261218.py: from inside the sandbox, a probe tries what it must not be able to do.

Run on the mini PC:  python3 -I scripts/wisp-chat/tests/test-wisp-sandbox-20261218.py
The sandbox itself needs x86_64 Linux with Landlock ABI 6 or newer; elsewhere only the seccomp filter's shape is checked.
"""
import errno
import importlib.util
import json
import os
import pathlib
import signal
import sys
import tempfile
import time
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parent.parent / "wisp-sandbox-20261218.py"
_spec = importlib.util.spec_from_file_location("wisp_sandbox", SCRIPT)
box = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(box)

LINUX = sys.platform.startswith("linux") and os.uname().machine == "x86_64" and box.landlock_abi() >= box.MIN_ABI
PYTHON = "/usr/bin/python3"

PROBE = r'''
import ctypes, errno, json, os, socket, subprocess, sys, threading
home, granted, work, parent = sys.argv[1:5]
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
report = {}

def attempt(name, action):
    try:
        action()
        report[name] = "ok"
    except OSError as why:
        report[name] = errno.errorcode.get(why.errno, str(why.errno))

def call(number, *args):
    if libc.syscall(ctypes.c_long(number), *[ctypes.c_long(a) for a in args]) < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))

def run_from_work():
    path = os.path.join(work, "made.sh")
    with open(path, "w") as f:
        f.write("#!/bin/sh\nexit 0\n")
    os.chmod(path, 0o755)
    subprocess.run([path], check=True)

def thread():
    t = threading.Thread(target=lambda: None)
    t.start()
    t.join()

attempt("tcp", lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM).close())
attempt("udp", lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).close())
attempt("tcp6", lambda: socket.socket(socket.AF_INET6, socket.SOCK_STREAM).close())
attempt("raw", lambda: socket.socket(socket.AF_INET, socket.SOCK_RAW, socket.IPPROTO_ICMP).close())
attempt("unix", lambda: socket.socket(socket.AF_UNIX, socket.SOCK_STREAM).close())
attempt("netlink", lambda: socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, 0).close())
attempt("pair", lambda: [s.close() for s in socket.socketpair()])
attempt("pair_dgram", lambda: [s.close() for s in socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)])
attempt("list_home", lambda: os.listdir(home))
attempt("list_ssh", lambda: os.listdir(os.path.join(home, ".ssh")))
attempt("read_profile", lambda: open(os.path.join(home, ".profile"), "rb").close())
attempt("read_granted", lambda: open(granted, "rb").read())
attempt("write_granted", lambda: open(granted, "ab").close())
def write_work():
    with open(os.path.join(work, "made.txt"), "w") as f:
        f.write("hi")

attempt("write_work", write_work)
attempt("run_from_work", run_from_work)
attempt("write_tmp", lambda: open("/tmp/wisp-sandbox-probe-20261218.txt", "w").close())
attempt("read_etc", lambda: open("/etc/hostname", "rb").close())
attempt("read_parent_environ", lambda: open(f"/proc/{parent}/environ", "rb").read())
attempt("signal_parent", lambda: os.kill(int(parent), 0))
attempt("setsid", os.setsid)
attempt("setpgid", lambda: os.setpgid(0, 0))
attempt("user_namespace", lambda: os.unshare(os.CLONE_NEWUSER))
attempt("io_uring", lambda: call(425, 1, 0))
attempt("ptrace", lambda: call(101, 16, int(parent), 0, 0))
attempt("bpf", lambda: call(321, 0, 0, 0))
attempt("run_true", lambda: subprocess.run(["/usr/bin/true"], check=True))
attempt("thread", thread)
print(json.dumps(report))
'''

EXPECTED = {
    "tcp": "EPERM", "udp": "EPERM", "tcp6": "EPERM", "raw": "EPERM", "unix": "EPERM", "netlink": "EPERM",
    "pair": "ok", "pair_dgram": "EPERM", "list_home": "EACCES", "list_ssh": "EACCES", "read_profile": "EACCES",
    "read_granted": "ok", "write_granted": "EACCES", "write_work": "ok", "run_from_work": "EACCES",
    "write_tmp": "EACCES", "read_etc": "ok", "read_parent_environ": "EACCES", "signal_parent": "EPERM",
    "setsid": "EPERM", "setpgid": "EPERM", "user_namespace": "EPERM", "io_uring": "EPERM", "ptrace": "EPERM",
    "bpf": "EPERM", "run_true": "ok", "thread": "ok",
}


class FilterShapeTests(unittest.TestCase):
    """The seccomp filter, as data (any system)."""

    def test_shape(self):
        program = box.seccomp_program()
        self.assertEqual(program[0], (box.LD_W_ABS, 0, 0, 4))  # the architecture comes first
        self.assertEqual(program[-1], (box.RET_K, 0, 0, box.RET_KILL_PROCESS))
        for i, (code, jt, jf, _) in enumerate(program):
            if code & 0x07 == 0x05:  # a jump: both targets are later lines
                self.assertLess(i + jt + 1, len(program))
                self.assertLess(i + jf + 1, len(program))
        denied = {k for code, _, _, k in program if code == box.JEQ_K}
        for number in box.DENIED.values():
            self.assertIn(number, denied)
        self.assertIn(41, denied)  # socket()

    def test_arguments(self):
        spec, program = box._parse(["--read", "/a", "--write", "/b", "--cpu-s", "3", "--", "/bin/x", "--y"])
        self.assertEqual((spec["read"], spec["write"], spec["cpu_s"], program), (["/a"], ["/b"], 3, ["/bin/x", "--y"]))
        for bad in (["--read"], ["--cpu-s", "-1", "--", "/x"], ["--other", "1", "--", "/x"], ["--read", "/a"]):
            with self.assertRaises(ValueError, msg=bad):
                box._parse(bad)


@unittest.skipUnless(LINUX, "the sandbox runs only on x86_64 Linux with Landlock ABI 6 or newer")
class SandboxTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.work = os.path.join(self.tmp.name, "work")
        os.mkdir(self.work)
        self.granted = os.path.join(self.tmp.name, "granted.txt")
        pathlib.Path(self.granted).write_text("granted", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def run_python(self, code, *args, **kwargs):
        return box.run([PYTHON, "-I", "-c", code, *args], **kwargs)

    def test_what_the_probe_can_and_cannot_do(self):
        code, out, err = self.run_python(PROBE, os.path.expanduser("~"), self.granted, self.work, str(os.getpid()),
                                         read=[self.granted], write=[self.work], fsize_mb=1)
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out), EXPECTED)
        self.assertFalse(os.path.exists("/tmp/wisp-sandbox-probe-20261218.txt"))

    def test_stdin_and_stdout(self):
        data = os.urandom(300_000)
        code, out, err = self.run_python("import sys; d = sys.stdin.buffer.read(); sys.stdout.buffer.write(d[::-1])",
                                         data=data)
        self.assertEqual((code, out), (0, data[::-1]), err)

    def test_cpu_limit(self):
        code, _, _ = self.run_python("while True: pass", cpu_s=1, seconds=15)
        self.assertIn(code, (-signal.SIGXCPU, -signal.SIGKILL))

    def test_memory_limit(self):
        code, _, err = self.run_python("bytearray(3 << 30)", as_mb=1024)
        self.assertEqual(code, 1)
        self.assertIn("MemoryError", err)

    def test_file_size_limit(self):
        code, _, err = self.run_python(f"open({os.path.join(self.work, 'big')!r}, 'wb').write(b'x' * (3 << 20))",
                                       write=[self.work], fsize_mb=1)
        self.assertNotEqual(code, 0)
        self.assertLessEqual(os.path.getsize(os.path.join(self.work, "big")), 1 << 20)

    def test_no_file_grows_without_a_size(self):  # fsize_mb's default, 0, is a limit of 0 bytes, not no limit
        path = os.path.join(self.work, "one")
        program = f"import os; os.write(os.open({path!r}, os.O_WRONLY | os.O_CREAT, 0o600), b'x')"
        code, _, err = self.run_python(program, write=[self.work])
        self.assertNotEqual(code, 0)
        self.assertIn("File too large", err)
        self.assertEqual(os.path.getsize(path), 0)

    def test_deadline(self):
        started = time.monotonic()
        with self.assertRaisesRegex(box.SandboxError, "ran past"):
            self.run_python("import time; time.sleep(30)", seconds=1)
        self.assertLess(time.monotonic() - started, 5)

    def test_output_cap(self):
        with self.assertRaisesRegex(box.SandboxError, "more than"):
            self.run_python("import sys; sys.stdout.buffer.write(b'x' * 5_000_000)", max_out=1_000_000)

    def test_what_it_started_is_stopped_too(self):
        code, out, err = self.run_python(
            "import subprocess, sys; p = subprocess.Popen(['/usr/bin/sleep', '60']); print(p.pid)")
        self.assertEqual(code, 0, err)
        child = int(out)
        for _ in range(100):
            try:
                os.kill(child, 0)
            except ProcessLookupError:
                break
            time.sleep(0.02)
        else:
            self.fail("the program's child outlived it")

    def test_refusals(self):
        with self.assertRaisesRegex(box.SandboxError, "couldn't be set up"):
            box.run([PYTHON, "-c", "pass"], read=["/nowhere/at/all"])
        with self.assertRaisesRegex(box.SandboxError, "couldn't be set up"):
            box.run(["python3", "-c", "pass"])
        with self.assertRaisesRegex(box.SandboxError, "couldn't be set up"):
            box.run([PYTHON, "-c", "pass"], read=["relative/path"])

    def test_a_granted_path_that_is_a_link_is_refused(self):
        """A link can't hand out what it points to: home, here, through a link to a file and one to a folder."""
        to_file = os.path.join(self.tmp.name, "link-to-file")
        to_folder = os.path.join(self.tmp.name, "link-to-folder")
        os.symlink(self.granted, to_file)
        os.symlink(self.work, to_folder)
        for grant in ({"read": [to_file]}, {"read_exec": [to_file]}, {"write": [to_folder]},
                      {"read": [os.path.join(self.tmp.name, "dangling")]}):
            if "dangling" in grant.get("read", [""])[0]:
                os.symlink("/etc/shadow", grant["read"][0])
            with self.assertRaisesRegex(box.SandboxError, "symbolic link", msg=grant):
                self.run_python("pass", **grant)
        code, out, err = self.run_python("import sys; print(open(sys.argv[1]).read())", self.granted,
                                         read=[self.granted])
        self.assertEqual((code, out.strip()), (0, b"granted"), err)  # the file itself is still fine

    def test_no_home_by_default(self):
        code, out, _ = self.run_python("import os; print(os.environ.get('HOME'), sorted(os.environ))")
        self.assertEqual(code, 0)
        self.assertIn("/nonexistent", out.decode())
        self.assertNotIn("SSH", out.decode())


class SetupTests(unittest.TestCase):
    def test_nothing_starts_when_its_watch_cant_be_set_up(self):
        from unittest import mock
        too_many = OSError(errno.EMFILE, "Too many open files")
        with mock.patch.object(box.selectors, "DefaultSelector", side_effect=too_many), \
                mock.patch.object(box.subprocess, "Popen") as popen:
            with self.assertRaises(OSError):
                box.run(["/bin/true"])
        popen.assert_not_called()  # a program started before its watch would be left running


if __name__ == "__main__":
    unittest.main(verbosity=2)
