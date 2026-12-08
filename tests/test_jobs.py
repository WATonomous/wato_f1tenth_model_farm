from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from farm import cli
from farm.jobs import submit, watch
from farm.jobs.watch import Look, Rules

S = "20261101_e7-hallway_r01"
BUSY, IDLE, UNKNOWN = Look(True, 100), Look(False, 100), Look(None, None)


class RulesTests(unittest.TestCase):
    def test_idle(self):
        r = Rules(1000, grace=10, warn=20, stop=30)
        self.assertEqual([r.step(t, IDLE) for t in (0, 9, 10, 29, 30, 31, 39, 40)],
                         ["go", "go", "go", "go", "warn", "go", "go", "idle"])

    def test_work_unknown_and_keep_reset_it(self):
        for look, keep in ((BUSY, False), (UNKNOWN, False), (IDLE, True)):
            r = Rules(1000, grace=0, warn=20, stop=30)
            r.step(0, IDLE)
            self.assertEqual(r.step(29, look, keep), "go")
            self.assertEqual(r.step(31, IDLE), "go")
            self.assertEqual(r.step(61, IDLE), "idle")

    def test_memory_needs_two_looks(self):
        r = Rules(1000, grace=100)
        self.assertEqual([r.step(t, Look(True, m)) for t, m in enumerate((1001, 900, 1001, 1001))], ["go", "go", "go", "memory"])


class WatchTests(unittest.TestCase):
    def test_parsing(self):
        pmon = "# gpu pid type sm mem\n    0   11  C  45 10 x\n    0   12  C   -  - x\n"
        self.assertTrue(watch.parse_pmon(pmon, {11}))
        self.assertFalse(watch.parse_pmon(pmon, {12}))
        self.assertFalse(watch.parse_pmon(pmon, {99}))       # others work, we do not
        self.assertIsNone(watch.parse_pmon("# gpu pid\n", {11}))
        self.assertEqual(watch.parse_memory("11, 500\n12, 70\n13, [N/A]\n", {11, 12, 13}), 570)
        self.assertIsNone(watch.parse_memory("", {11}))

    def run_watch(self, code, rules, looker, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            rc = watch.run([sys.executable, "-c", code], 1000, poll=0.1, rules=rules, looker=looker, **kwargs)
        return rc, out.getvalue()

    def test_passes_the_exit_status_on(self):
        self.assertEqual(self.run_watch("raise SystemExit(3)", Rules(1000), lambda p: BUSY)[0], 3)

    def test_ends_idle_and_greedy_commands_with_their_children(self):
        code = "import subprocess,sys; subprocess.Popen(['sleep', '60']).wait()"
        for rules, look, expected in ((Rules(1000, grace=0, warn=.2, stop=.5), IDLE, watch.IDLE_EXIT),
                                      (Rules(1000), Look(True, 2000), watch.MEMORY_EXIT)):
            seen: set[int] = set()
            start = time.monotonic()
            rc, out = self.run_watch(code, rules, lambda pids: seen.update(pids) or look)
            self.assertEqual(rc, expected)
            self.assertLess(time.monotonic() - start, 10)
            self.assertIn("ending the job", out)
            self.assertGreaterEqual(len(seen), 2)
            time.sleep(0.2)
            self.assertFalse([p for p in seen if Path(f"/proc/{p}/cmdline").exists() and Path(f"/proc/{p}/cmdline").read_bytes()])

    def test_keep_file(self):
        with tempfile.TemporaryDirectory() as d:
            keep = Path(d) / "keep"
            keep.touch()
            rc, _ = self.run_watch("import time; time.sleep(1)", Rules(1000, grace=0, warn=.1, stop=.3), lambda p: IDLE, keep=keep)
        self.assertEqual(rc, 0)


class SubmitTests(unittest.TestCase):
    def test_script(self):
        text = submit.Label(S, gpu="rtx_4090", limit=5).script()
        for part in ("--gres=shard:rtx_4090:10240,tmpdisk:2048", "--time=01:00:00", "--mem=16G", "--vram 10240",
                     "--max-vram 9216", "--allow-shared-gpu", "--limit 5", f"autolabel run {S} "):
            self.assertIn(part, text)
        self.assertNotIn("gres=gpu", text)
        self.assertNotIn("--resume", text)
        self.assertIn('--verify-weights "/mnt/wato-drive2/$USER/weights/siglip2-so400m-naflex"', text)
        self.assertNotIn("--verify-weights", submit.Label(S, verify=False).script())

    def test_bad_requests(self):
        for bad in (dict(session="a; rm"), dict(session=S, resume="$(x)"), dict(session=S, gpu="a b"), dict(session=S, vram=30000),
                    dict(session=S, vram=100), dict(session=S, time="25:00:00"), dict(session=S, time="1h"), dict(session=S, time="00:00:00"),
                    dict(session=S, cpus=64), dict(session=S, mem_gb=500), dict(session=S, limit=0), dict(session=S, mode="x")):
            with self.assertRaises(submit.JobError, msg=bad):
                submit.Label(**bad).script()
        self.assertRaises(submit.JobError, submit.job_id, "12; ls")
        self.assertRaises(submit.JobError, submit.ssh, "-oProxyCommand=x", "true")

    def test_one_at_a_time_and_only_our_own(self):
        queue = "5|f1t-label|RUNNING|10:00|n1\n6|asd-dev|RUNNING|1:00|n2"
        with tempfile.TemporaryDirectory() as d, mock.patch.object(submit, "ssh", return_value=queue) as ssh:
            self.assertRaisesRegex(submit.JobError, "one at a time", submit.submit, "h", submit.Label(S), Path(d))
            self.assertRaises(submit.JobError, submit.cancel, "h", "6")
            self.assertFalse([c for c in ssh.call_args_list if "sbatch" in c[0][1] or "scancel" in c[0][1]])
            submit.cancel("h", "5")
            self.assertEqual(ssh.call_args[0][1], "scancel 5")

    def test_the_session_is_copied_only_if_the_cluster_lacks_it(self):
        def run(there, local=b'{"a": 1}'):
            def answer(host, command, stdin=""):
                if "squeue" in command:
                    return ""
                if "sha256sum" in command:
                    return "login banner\n" + there
                return "77" if "sbatch" in command else "/mnt/drive"

            with tempfile.TemporaryDirectory() as d, mock.patch.object(submit, "ssh", side_effect=answer) as ssh, \
                    mock.patch.object(submit.subprocess, "run", return_value=mock.Mock(returncode=0)) as rsync:
                if local is not None:
                    (Path(d) / "session.json").write_bytes(local)
                try:
                    return submit.submit("h", submit.Label(S), Path(d)), rsync.call_count, any("sbatch" in c[0][1] for c in ssh.call_args_list)
                except submit.JobError as e:
                    self.assertFalse(rsync.called or any("sbatch" in c[0][1] for c in ssh.call_args_list))
                    return str(e)

        same = __import__("hashlib").sha256(b'{"a": 1}').hexdigest()
        self.assertEqual(run("none"), ("77", 1, True))                 # only here: copied
        self.assertEqual(run(same), ("77", 0, True))                   # the same on both: not copied
        self.assertEqual(run(same, local=None), ("77", 0, True))       # only there (extracted on the cluster)
        self.assertIn("different extraction", run("0" * 64))           # differs: never overwritten
        self.assertIn("neither here nor", run("none", local=None))
        self.assertIn("no session.json", run("incomplete"))

    def test_pull_never_overwrites(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "run-1").mkdir()
            with mock.patch.object(submit, "ssh") as ssh:
                self.assertRaisesRegex(submit.JobError, "already here", submit.pull, "h", "run-1", Path(d))
                ssh.assert_not_called()

    def test_without_submit_nothing_is_sent(self):
        with mock.patch.object(submit, "ssh", return_value="ok") as ssh, contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(["job", "label", S]), 0)
        self.assertIn("--test-only", ssh.call_args[0][1])
        self.assertEqual(ssh.call_count, 1)
        self.assertIn("not sent", out.getvalue())

    def test_watch_from_the_command_line(self):
        self.assertEqual(cli.main(["job", "watch", "--vram", "1000", "--", sys.executable, "-c", "raise SystemExit(4)"]), 4)


if __name__ == "__main__":
    unittest.main()
