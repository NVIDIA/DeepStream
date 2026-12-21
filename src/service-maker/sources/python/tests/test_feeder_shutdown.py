# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise Pipeline/Feeder destruction while BufferProvider.generate is blocked."""

import faulthandler
import gc
import subprocess
import sys
import threading
import time

import pytest


@pytest.mark.parametrize("mode", ["outside", "inside_data", "inside_eos"])
def test_feeder_shutdown_releases_gil(mode: str) -> None:
    result = subprocess.run(
        [sys.executable, __file__, mode],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    # GStreamer criticals can leave a successful process exit status.
    assert "GST_IS_APP_SRC" not in result.stderr, result.stderr
    assert "gst_app_src_push_buffer returned" not in result.stderr, result.stderr
    assert "all runs freed" in result.stdout


def run_shutdown_cycles(mode: str) -> None:
    from pyservicemaker import Buffer, BufferProvider, Feeder, Pipeline

    inside_generate = mode != "outside"

    class BlockingFeed(BufferProvider):
        def __init__(self) -> None:
            super().__init__()
            self.entered = threading.Event()
            self.left = threading.Event()
            self.release = threading.Event()
            self.generated = 0
            self.timed_out = False

        def generate(self, size: int) -> Buffer:
            self.entered.set()
            if inside_generate:
                # Wait releases the GIL while Feeder destruction joins this worker.
                self.timed_out = not self.release.wait(5)
                self.generated += 1
                return Buffer([0] * 16) if mode == "inside_data" else Buffer()
            self.generated += 1
            self.left.set()
            return Buffer()

    for cycle in range(3):
        faulthandler.dump_traceback_later(10, exit=True)
        feed = BlockingFeed()
        pipeline = Pipeline(f"feeder-shutdown-{cycle}")
        pipeline.add("appsrc", "src", {"caps": "application/octet-stream", "format": 3})
        pipeline.add("fakesink", "sink", {"sync": False})
        pipeline.link("src", "sink")
        pipeline.attach("src", Feeder("feeder", feed), tips="need-data/enough-data")

        waiter = threading.Thread(target=pipeline.wait, daemon=True)
        pipeline.start()
        waiter.start()
        if not feed.entered.wait(5):
            raise AssertionError("Feeder never entered BufferProvider.generate")

        if not inside_generate:
            if not feed.left.wait(5):
                raise AssertionError("Feeder never left BufferProvider.generate")
            time.sleep(0.2)

        pipeline.stop()
        waiter.join(5)
        assert not waiter.is_alive(), "wait() did not complete after stop()"

        timer = None
        if inside_generate:
            # This timer must acquire the GIL while Feeder destruction waits for the worker.
            timer = threading.Timer(0.2, feed.release.set)
            timer.start()

        del pipeline
        gc.collect()

        if timer is not None:
            timer.join(5)
            assert not timer.is_alive()

        if feed.timed_out or feed.generated != 1:
            raise AssertionError(f"Unexpected provider completion: {feed.timed_out=}, {feed.generated=}")
        faulthandler.cancel_dump_traceback_later()

    print("all runs freed", flush=True)


if __name__ == "__main__":
    run_shutdown_cycles(sys.argv[1])
