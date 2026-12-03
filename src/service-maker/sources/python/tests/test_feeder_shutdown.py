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


@pytest.mark.parametrize("inside_generate", [False, True])
def test_feeder_shutdown_releases_gil(inside_generate: bool) -> None:
    result = subprocess.run(
        [sys.executable, __file__, str(int(inside_generate))],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "all runs freed" in result.stdout


def run_shutdown_cycles(inside_generate: bool) -> None:
    from pyservicemaker import Buffer, BufferProvider, Feeder, Pipeline

    class BlockingFeed(BufferProvider):
        def __init__(self, inside: bool) -> None:
            super().__init__()
            self.inside = inside
            self.entered = threading.Event()
            self.left = threading.Event()
            self.release = threading.Event()
            self.generated = 0

        def generate(self, size: int) -> Buffer:
            self.entered.set()
            if self.inside:
                # Wait releases the GIL while Feeder destruction joins this worker.
                self.release.wait(5)
                self.generated += 1
                # Return a non-empty buffer during teardown to ensure eos_ does
                # not override shutdown and keep the worker alive.
                return Buffer([0] * 16)
            self.generated += 1
            self.left.set()
            return Buffer()

    for cycle in range(3):
        faulthandler.dump_traceback_later(10, exit=True)
        feed = BlockingFeed(inside=inside_generate)
        pipeline = Pipeline(f"feeder-shutdown-{cycle}")
        pipeline.add("appsrc", "src", {"caps": "application/octet-stream", "format": 3})
        pipeline.add("fakesink", "sink", {"sync": False})
        pipeline.link("src", "sink")
        pipeline.attach("src", Feeder("feeder", feed), tips="need-data/enough-data")

        waiter = threading.Thread(target=pipeline.wait, daemon=True)
        pipeline.start()
        waiter.start()
        assert feed.entered.wait(5), "Feeder never entered BufferProvider.generate"

        if not inside_generate:
            assert feed.left.wait(5), "Feeder never left BufferProvider.generate"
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

        assert feed.generated > 0
        faulthandler.cancel_dump_traceback_later()

    print("all runs freed", flush=True)


if __name__ == "__main__":
    run_shutdown_cycles(bool(int(sys.argv[1])))
