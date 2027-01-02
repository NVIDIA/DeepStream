# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Probe delivery at startup, including an initial seek and a delayed main loop."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def slow_loop_env(directory: Path) -> dict:
    """Delay g_main_loop_run by 50 ms, the same shim as the issue repro."""
    source = directory / "slow_loop.c"
    library = directory / "slow_loop.so"
    source.write_text(
        "#include <dlfcn.h>\n"
        "#include <unistd.h>\n"
        "\n"
        "void g_main_loop_run(void *loop) {\n"
        "  usleep(50000);\n"
        "  void *glib = dlopen(\"libglib-2.0.so.0\", RTLD_NOW);\n"
        "  ((void (*)(void *))dlsym(glib, \"g_main_loop_run\"))(loop);\n"
        "}\n"
    )
    compiled = subprocess.run(
        ["gcc", "-shared", "-fPIC", "-o", str(library), str(source), "-ldl"],
        capture_output=True, text=True,
    )
    assert compiled.returncode == 0, compiled.stderr
    env = os.environ.copy()
    previous = env.get("LD_PRELOAD")
    env["LD_PRELOAD"] = str(library) if not previous else f"{library}:{previous}"
    return env


def run_child(kind: str, env: dict | None = None) -> dict:
    process = subprocess.run(
        [sys.executable, __file__, kind],
        capture_output=True, text=True, timeout=60, env=env,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    results = [line[7:] for line in process.stdout.splitlines() if line.startswith("RESULT ")]
    assert len(results) == 1, process.stdout + process.stderr
    return json.loads(results[0])


def test_startup_sees_every_buffer() -> None:
    result = run_child("startup")
    assert result["seen"] == 30
    assert result["first_pts"] == 0
    assert result["eos"] == 1


def test_seek_before_start_keeps_the_requested_frame() -> None:
    result = run_child("seek")
    assert result["eos"] == 1
    # The preroll is not delivered. The remaining buffers start at the seek
    # position, and only the first of those is written.
    assert result["seen"] == 11
    # SNAP_BEFORE can land on the frame that starts just before 1 second.
    assert result["first_pts"] >= 900_000_000
    assert result["size"] == 115200


def test_seek_before_activate_keeps_the_requested_frame() -> None:
    result = run_child("seek-activate")
    assert result["eos"] == 1
    assert result["seen"] == 11
    assert result["first_pts"] >= 900_000_000
    assert result["size"] == 115200


def test_prepare_does_not_call_the_handler() -> None:
    result = run_child("prepare")
    # prepare() only goes to PAUSED. Its preroll is not delivered, and going on
    # to PLAYING does not push that buffer again.
    assert result["seen_during_prepare"] == 0
    assert result["seen"] >= 1
    assert result["first_pts"] > 0
    assert result["eos"] == 1


def test_delayed_startup_sees_every_buffer(tmp_path: Path) -> None:
    result = run_child("delayed", slow_loop_env(tmp_path))
    assert result["seen"] == 300
    assert result["first_pts"] == 0
    assert result["eos"] == 1


def test_delayed_activate_skips_prepare_preroll(tmp_path: Path) -> None:
    result = run_child("delayed-activate", slow_loop_env(tmp_path))
    assert result["seen_during_prepare"] == 0
    assert result["seen"] == 29
    assert result["first_pts"] == 33_333_333
    assert result["eos"] == 1


def test_delayed_appsrc_sees_the_buffer(tmp_path: Path) -> None:
    result = run_child("appsrc", slow_loop_env(tmp_path))
    assert result["seen"] == 1
    assert result["first_pts"] == 0
    assert result["eos"] == 1


def report(payload: dict) -> None:
    print("RESULT " + json.dumps(payload), flush=True)


def run_counted_start(num_buffers: int, name: str) -> None:
    from pyservicemaker import BufferOperator, EOSMessage, Pipeline, Probe

    class Count(BufferOperator):
        def __init__(self) -> None:
            super().__init__()
            self.seen = 0
            self.first_pts = None

        def handle_buffer(self, buffer) -> bool:
            if self.first_pts is None:
                self.first_pts = buffer.timestamp
            self.seen += 1
            return True

    count = Count()
    eos = {"n": 0}

    def on_message(message) -> None:
        if isinstance(message, EOSMessage):
            eos["n"] += 1

    pipeline = Pipeline(name)
    pipeline.add("videotestsrc", "src", {"num-buffers": num_buffers})
    pipeline.add("fakesink", "sink", {"sync": False})
    pipeline.link("src", "sink")
    pipeline.attach("src", Probe("count", count))
    pipeline.start(on_message).wait()
    report({"seen": count.seen, "first_pts": count.first_pts, "eos": eos["n"]})


def run_startup() -> None:
    run_counted_start(30, "probe-startup")


def run_delayed() -> None:
    run_counted_start(300, "probe-delayed")


def run_seek_pipeline(activate: bool) -> None:
    from pyservicemaker import BufferOperator, EOSMessage, Pipeline, Probe

    class FirstOnly(BufferOperator):
        def __init__(self) -> None:
            super().__init__()
            self.seen = 0
            self.first_pts = None

        def handle_buffer(self, buffer) -> bool:
            self.seen += 1
            if self.first_pts is None:
                self.first_pts = buffer.timestamp
                return True
            return False

    count = FirstOnly()
    eos = {"n": 0}

    def on_message(message) -> None:
        if isinstance(message, EOSMessage):
            eos["n"] += 1

    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "frame.raw"
        pipeline = Pipeline("probe-seek")
        pipeline.add("videotestsrc", "src", {"num-buffers": 12})
        pipeline.add("capsfilter", "caps", {
            "caps": "video/x-raw,format=I420,width=320,height=240,framerate=30/1",
        })
        pipeline.add("filesink", "sink", {"location": str(output), "sync": False})
        pipeline.link("src", "caps", "sink")
        pipeline.attach("caps", Probe("first", count))
        pipeline.seek(1.0)
        if activate:
            pipeline.prepare(on_message).activate().wait()
        else:
            pipeline.start(on_message).wait()
        report({
            "seen": count.seen,
            "first_pts": count.first_pts,
            "eos": eos["n"],
            "size": output.stat().st_size,
        })


def run_seek() -> None:
    run_seek_pipeline(False)


def run_seek_activate() -> None:
    run_seek_pipeline(True)


def run_prepare() -> None:
    import time

    from pyservicemaker import BufferOperator, EOSMessage, Pipeline, Probe

    class Count(BufferOperator):
        def __init__(self) -> None:
            super().__init__()
            self.seen = 0
            self.first_pts = None

        def handle_buffer(self, buffer) -> bool:
            if self.first_pts is None:
                self.first_pts = buffer.timestamp
            self.seen += 1
            return True

    count = Count()
    eos = {"n": 0}

    def on_message(message) -> None:
        if isinstance(message, EOSMessage):
            eos["n"] += 1

    pipeline = Pipeline("probe-prepare")
    pipeline.add("videotestsrc", "src", {"num-buffers": 8})
    pipeline.add("fakesink", "sink", {"sync": False})
    pipeline.link("src", "sink")
    pipeline.attach("src", Probe("count", count))
    pipeline.prepare(on_message)
    time.sleep(0.3)
    seen_during_prepare = count.seen
    pipeline.activate().wait()
    report({
        "seen_during_prepare": seen_during_prepare,
        "seen": count.seen,
        "first_pts": count.first_pts,
        "eos": eos["n"],
    })


def run_delayed_activate() -> None:
    import time

    from pyservicemaker import BufferOperator, EOSMessage, Pipeline, Probe

    class Count(BufferOperator):
        def __init__(self) -> None:
            super().__init__()
            self.seen = 0
            self.first_pts = None

        def handle_buffer(self, buffer) -> bool:
            if self.first_pts is None:
                self.first_pts = buffer.timestamp
            self.seen += 1
            return True

    count = Count()
    eos = {"n": 0}

    def on_message(message) -> None:
        if isinstance(message, EOSMessage):
            eos["n"] += 1

    pipeline = Pipeline("probe-delayed-activate")
    pipeline.add("videotestsrc", "src", {"num-buffers": 30})
    pipeline.add("capsfilter", "caps", {
        "caps": "video/x-raw,format=I420,width=320,height=240,framerate=30/1",
    })
    pipeline.add("fakesink", "sink", {"sync": False})
    pipeline.link("src", "caps", "sink")
    pipeline.attach("src", Probe("count", count))
    pipeline.prepare(on_message)
    time.sleep(0.3)
    seen_during_prepare = count.seen
    pipeline.activate().wait()
    report({
        "seen_during_prepare": seen_during_prepare,
        "seen": count.seen,
        "first_pts": count.first_pts,
        "eos": eos["n"],
    })


def run_appsrc() -> None:
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    from pyservicemaker import (
        Buffer, BufferOperator, BufferProvider, EOSMessage, Feeder, Pipeline, Probe,
    )

    Gst.init(None)

    class Once(BufferProvider):
        def __init__(self) -> None:
            super().__init__()
            self.sent = False

        def generate(self, size: int) -> Buffer:
            if self.sent:
                return Buffer()
            self.sent = True
            native = Gst.Buffer.new_allocate(None, 16, None)
            native.memset(0, 0, 16)
            native.pts = 0
            return Buffer(native)

    class Count(BufferOperator):
        def __init__(self) -> None:
            super().__init__()
            self.seen = 0
            self.first_pts = None

        def handle_buffer(self, buffer) -> bool:
            if self.first_pts is None:
                self.first_pts = buffer.timestamp
            self.seen += 1
            return True

    count = Count()
    eos = {"n": 0}

    def on_message(message) -> None:
        if isinstance(message, EOSMessage):
            eos["n"] += 1

    pipeline = Pipeline("probe-appsrc")
    pipeline.add("appsrc", "src", {
        "caps": "application/octet-stream",
        "format": 3,
        "do-timestamp": False,
    })
    pipeline.add("fakesink", "sink", {"sync": False})
    pipeline.link("src", "sink")
    pipeline.attach("src", Feeder("feed", Once()), tips="need-data/enough-data")
    pipeline.attach("src", Probe("count", count))
    pipeline.start(on_message).wait()
    report({"seen": count.seen, "first_pts": count.first_pts, "eos": eos["n"]})


if __name__ == "__main__":
    {
        "startup": run_startup,
        "delayed": run_delayed,
        "seek": run_seek,
        "seek-activate": run_seek_activate,
        "prepare": run_prepare,
        "delayed-activate": run_delayed_activate,
        "appsrc": run_appsrc,
    }[sys.argv[1]]()
