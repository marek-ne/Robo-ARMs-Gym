"""Wait loop, GitHub/node agents, and public docs. No network and no GPU."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import unittest.mock
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib import request

from governance.admit import wait_for_capacity
from governance.github_agent import dedup, render
from governance.node_agent import begin_reserve, handle_probe, make_handler, status
from governance.public import scrub
from governance.metrics import EXAM_EPISODES, GOAL_WITHIN_M, MIN_SUCCESS_RATE
from governance.publish_exam import append_clip_markdown, publish
from twin.gif import encode_gif
from twin.paths import repo_root


class WaitTests(unittest.TestCase):
    def test_wait_retries_busy_then_admits(self) -> None:
        clock = {"t": 0.0}
        n = {"admit": 0}

        def do_admit() -> dict:
            n["admit"] += 1
            if n["admit"] < 3:
                return {"admitted": False, "reason": "busy", "worker": "gym-runner"}
            return {"admitted": True, "reason": "ok", "worker": "gym-runner", "model": "gym-probe"}

        slept: list[float] = []

        def sleep(seconds: float) -> None:
            slept.append(seconds)
            clock["t"] += seconds

        receipt = wait_for_capacity(
            admit_fn=do_admit,
            timeout_s=100,
            interval_s=5,
            sleep_fn=sleep,
            now_fn=lambda: clock["t"],
        )
        self.assertTrue(receipt["admitted"])
        self.assertEqual(n["admit"], 3)
        self.assertEqual(slept, [5, 5])

    def test_wait_times_out(self) -> None:
        clock = {"t": 0.0}

        def sleep(seconds: float) -> None:
            clock["t"] += seconds

        receipt = wait_for_capacity(
            admit_fn=lambda: {"admitted": False, "reason": "busy", "worker": "gym-runner"},
            timeout_s=2,
            interval_s=1,
            sleep_fn=sleep,
            now_fn=lambda: clock["t"],
        )
        self.assertFalse(receipt["admitted"])
        self.assertEqual(receipt["reason"], "capacity-timeout")

    def test_cloud_fallback_does_not_wait(self) -> None:
        n = {"admit": 0}

        def do_admit() -> dict:
            n["admit"] += 1
            return {"admitted": False, "reason": "cloud-fallback", "worker": "gym-runner"}

        receipt = wait_for_capacity(
            admit_fn=do_admit,
            timeout_s=30,
            interval_s=1,
            sleep_fn=lambda s: None,
            now_fn=lambda: 0.0,
        )
        self.assertEqual(receipt["reason"], "cloud-fallback")
        self.assertEqual(n["admit"], 1)

    def test_reserve_is_kicked_while_busy(self) -> None:
        kicks = {"n": 0}
        clock = {"t": 0.0}

        def do_admit() -> dict:
            if kicks["n"] == 0:
                return {"admitted": False, "reason": "busy", "worker": "gym-runner"}
            return {"admitted": True, "reason": "ok", "worker": "gym-runner"}

        def kick() -> None:
            kicks["n"] += 1

        def sleep(seconds: float) -> None:
            clock["t"] += seconds

        receipt = wait_for_capacity(
            admit_fn=do_admit,
            reserve_fn=kick,
            timeout_s=10,
            interval_s=1,
            sleep_fn=sleep,
            now_fn=lambda: clock["t"],
        )
        self.assertTrue(receipt["admitted"])
        self.assertGreaterEqual(kicks["n"], 1)


class GitHubAgentTests(unittest.TestCase):
    def test_comments_have_no_lab_names(self) -> None:
        for kind in ("received", "waiting", "admitted", "duplicate", "timeout"):
            body = render(kind, waited_s=120, reason="busy")
            lowered = body.lower()
            self.assertNotIn("node-d", lowered)
            self.assertNotIn("vllm", lowered)
            self.assertNotIn("nvidia", lowered)
            self.assertNotIn("192.168", lowered)

    def test_dedup_keeps_the_oldest_run(self) -> None:
        runs = [
            {"id": 10, "status": "in_progress", "pull_requests": [{"number": 1}]},
            {"id": 20, "status": "queued", "pull_requests": [{"number": 1}]},
        ]
        self.assertTrue(dedup(1, 10, runs)["ok"])
        self.assertFalse(dedup(1, 20, runs)["ok"])
        self.assertTrue(dedup(2, 20, runs)["ok"])


class NodeAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.lease = str(Path(self.tmp.name) / "lease.json")
        self.env = unittest.mock.patch.dict(os.environ, {"ROBOARM_LEASE": self.lease}, clear=False)
        self.env.start()

    def tearDown(self) -> None:
        self.env.stop()
        self.tmp.cleanup()

    def test_status_ready_and_busy(self) -> None:
        ready = status(gpu=lambda: {"free_mib": 12000, "processes": []})
        self.assertTrue(ready["admitted"])
        busy = status(gpu=lambda: {"free_mib": 100, "processes": []})
        self.assertFalse(busy["admitted"])
        self.assertEqual(busy["reason"], "busy")
        self.assertEqual(busy["worker"], "gym-runner")
        self.assertNotIn("gpu_free_mib", busy)

    def test_probe_http_ready_and_busy(self) -> None:
        code, body = handle_probe(
            {"messages": [{"role": "user", "content": "ready"}]},
            gpu=lambda: {"free_mib": 12000, "processes": []},
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["model"], "gym-probe")
        self.assertEqual(body["choices"][0]["message"]["content"], "ready")
        code, body = handle_probe(
            {"messages": [{"role": "user", "content": "ready reserve:99"}]},
            gpu=lambda: {"free_mib": 10, "processes": []},
        )
        self.assertEqual(code, 503)
        self.assertEqual(body["error"]["message"], "busy")

    def test_begin_reserve_runs_hook_once(self) -> None:
        calls: list[str] = []

        def run(cmd, **kwargs):
            calls.append(str(cmd))

            class Result:
                returncode = 0
                stdout = ""
                stderr = ""

            return Result()

        with unittest.mock.patch.dict(os.environ, {"ROBOARM_GPU_RESERVE_CMD": "drain-card"}):
            first = begin_reserve("run-1", run=run)
            second = begin_reserve("run-1", run=run)
        self.assertTrue(first["started"])
        self.assertFalse(second["started"])
        self.assertEqual(calls, ["drain-card"])

    def test_http_health(self) -> None:
        handler = make_handler(gpu=lambda: {"free_mib": 12000, "processes": []})
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            port = httpd.server_address[1]
            with request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(payload["admitted"])
            self.assertEqual(payload["worker"], "gym-runner")
        finally:
            httpd.shutdown()
            httpd.server_close()


class ExamClipTests(unittest.TestCase):
    def test_gif_from_pngs(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(4):
                Image.new("RGB", (32, 24), (i * 40, 10, 20)).save(root / f"frame-{i:04d}.png")
            out = root / "exam.gif"
            encode_gif(root, out, max_frames=4, width=32)
            self.assertTrue(out.is_file())
            self.assertGreater(out.stat().st_size, 20)

    def test_publish_appends_raw_gif(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gif = Path(tmp) / "exam.gif"
            gif.write_bytes(b"GIF89a")
            comment = Path(tmp) / "certificate.md"
            comment.write_text("## Train certificate — pass\n", encoding="utf-8")
            with unittest.mock.patch("governance.publish_exam._run"):
                urls = publish(
                    repo="marek-ne/Robo-ARMs-Gym",
                    pr="7",
                    skill="barrier",
                    gif=gif,
                    mp4=None,
                    comment_md=comment,
                    run_id="99",
                    token="t",
                )
            body = comment.read_text(encoding="utf-8")
            self.assertIn("raw.githubusercontent.com/marek-ne/Robo-ARMs-Gym/exam/pr-7/", urls["gif"])
            self.assertIn("![exam](", body)
            self.assertIn("## Exam clip", body)

    def test_append_without_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            comment = Path(tmp) / "c.md"
            comment.write_text("body\n", encoding="utf-8")
            append_clip_markdown(comment, {})
            self.assertIn("not published", comment.read_text(encoding="utf-8"))


class PublicDocsTests(unittest.TestCase):
    def test_github_docs_have_no_lab_inventory(self) -> None:
        root = repo_root()
        paths = [
            root / "README.md",
            root / "CONTRIBUTING.md",
            root / "GOVERNANCE.md",
            root / "docs" / "examples.md",
            root / "docs" / "GUIDE.md",
            root / "docs" / "README.md",
            root / "docs" / "agents.md",
            root / ".github" / "PULL_REQUEST_TEMPLATE.md",
        ]
        banned = ("node-d", "node d", "vllm", "nvidia-smi", "192.168.", "captiva")
        for path in paths:
            text = path.read_text(encoding="utf-8").lower()
            for needle in banned:
                self.assertNotIn(needle, text, msg=f"{path} contains {needle!r}")

    def test_guide_has_the_visitor_sections(self) -> None:
        text = (repo_root() / "docs" / "GUIDE.md").read_text(encoding="utf-8").lower()
        for heading in ("what you need to know", "how you get there", "what's available", "what is expected", "output", "target metrics"):
            self.assertIn(heading, text)

    def test_target_metrics_are_the_exam_bar(self) -> None:
        self.assertEqual(EXAM_EPISODES, 50)
        self.assertEqual(MIN_SUCCESS_RATE, 1.0)
        self.assertEqual(GOAL_WITHIN_M, 0.02)
        guide = (repo_root() / "docs" / "GUIDE.md").read_text(encoding="utf-8")
        self.assertIn("50/50", guide)
        self.assertIn("2 cm", guide)
        self.assertIn("jaw", guide.lower())
        self.assertIn("path length", guide.lower())

    def test_scrub_strips_hosts(self) -> None:
        self.assertEqual(scrub("Node D at 192.168.0.119 with vLLM"), "runner at runner with runner")


if __name__ == "__main__":
    unittest.main()
