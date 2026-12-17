# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Check feeder failure and EOS in a separate process."""

import json
import subprocess
import sys

import pytest


@pytest.mark.parametrize("case, error", [
    ("raise", "ValueError: provider failed"),
    ("none", "TypeError: BufferProvider.generate() must return a Buffer"),
    ("bytes", "TypeError: BufferProvider.generate() must return a Buffer"),
    ("missing", "NotImplementedError: BufferProvider.generate() must be overridden"),
])
def test_provider_exception(case: str, error: str) -> None:
    child = subprocess.run(
        [sys.executable, __file__, case], capture_output=True, text=True, timeout=30
    )
    assert child.returncode == 0, child.stdout + child.stderr
    assert child.stderr.count(error) == 1, child.stderr
    assert "BufferProvider.generate" in child.stderr
    reports = [line[7:] for line in child.stdout.splitlines() if line.startswith("RESULT ")]
    assert len(reports) == 1, child.stdout + child.stderr
    if case == "missing":
        assert json.loads(reports[0]) == {"calls": 0, "buffers": 0, "eos": 1}
    else:
        assert json.loads(reports[0]) == {"calls": 5, "buffers": 4, "eos": 1}


def run_feeder(case: str) -> None:
    from pyservicemaker import Buffer, BufferOperator, BufferProvider, EOSMessage, Feeder, Pipeline, Probe

    class Provider(BufferProvider):
        calls = 0

        def generate(self, size: int) -> Buffer | bytes | None:
            self.calls += 1
            if self.calls == 5:
                if case == "none":
                    return None
                if case == "bytes":
                    return b"payload"
                raise ValueError("provider failed")
            return Buffer([0] * 16)

    class Count(BufferOperator):
        buffers = 0

        def handle_buffer(self, buffer) -> bool:
            self.buffers += 1
            return True

    provider = BufferProvider() if case == "missing" else Provider()
    count = Count()
    events = []
    pipeline = Pipeline("feed-error")
    pipeline.add("appsrc", "src", {"caps": "application/octet-stream", "format": 3})
    pipeline.add("fakesink", "sink", {"sync": False})
    pipeline.link("src", "sink")
    pipeline.attach("src", Feeder("feed", provider), tips="need-data/enough-data")
    pipeline.attach("src", Probe("count", count))
    pipeline.start(lambda message: events.append(isinstance(message, EOSMessage)))
    pipeline.wait()
    result = dict(calls=getattr(provider, "calls", 0), buffers=count.buffers, eos=sum(events))
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    run_feeder(sys.argv[1])
