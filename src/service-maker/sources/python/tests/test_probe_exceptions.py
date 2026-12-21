# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Exercise GStreamer callbacks in children so a native abort cannot kill pytest."""

import json
import subprocess
import sys

import pytest


def run_child(kind: str, fault: str) -> dict:
    process = subprocess.run(
        [sys.executable, __file__, kind, fault],
        capture_output=True, text=True, timeout=30,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    results = [line[7:] for line in process.stdout.splitlines() if line.startswith("RESULT ")]
    assert len(results) == 1, process.stdout + process.stderr
    result = json.loads(results[0])
    assert result["eos"] == 1
    return result


@pytest.mark.parametrize("kind", ["buffer", "metadata", "observer"])
def test_python_exception(kind: str) -> None:
    result = run_child(kind, "raise")
    assert result["errors"] == [
        ["ValueError", "bad batch 3", True],
        ["ValueError", "bad batch 4", True],
    ]
    assert result["calls"] == 12
    # Both failing buffers pass. A later explicit False still drops the buffer.
    assert result["passed"] == [
        n for n in range(1, 13) if kind != "buffer" or n != 6
    ]


@pytest.mark.parametrize("kind", ["buffer", "metadata", "observer"])
def test_missing_override(kind: str) -> None:
    result = run_child(kind, "missing")
    assert len(result["passed"]) == 12
    assert len(result["errors"]) == 12
    assert all(error[0] == "NotImplementedError" for error in result["errors"])


def test_invalid_bool_conversion() -> None:
    result = run_child("buffer", "invalid")
    assert len(result["errors"]) == 1
    assert result["errors"][0][0] == "TypeError"
    assert result["calls"] == 12
    assert result["passed"] == [i for i in range(1, 13) if i != 6]


def run_probe(kind: str, fault: str) -> None:
    from pyservicemaker import (
        BatchMetadataOperator, BufferObserver, BufferOperator, EOSMessage,
        Pipeline, Probe, register_probe,
    )

    errors, passed, messages = [], [], []
    calls = 0

    def report(error) -> None:
        errors.append([
            error.exc_type.__name__, str(error.exc_value), error.exc_traceback is not None,
        ])

    def process() -> None:
        nonlocal calls
        calls += 1
        if fault == "raise" and calls in (3, 4):
            raise ValueError(f"bad batch {calls}")

    class Operator(BufferOperator):
        def handle_buffer(self, buffer):
            process()
            if fault == "invalid" and calls == 3:
                return "wrong return type"
            return calls != 6

    class Observer(BufferObserver):
        def handle_buffer(self, buffer) -> None:
            process()

    class Metadata(BatchMetadataOperator):
        def handle_metadata(self, batch) -> None:
            process()

    if fault == "missing":
        # Leave the selected subclass with only the inherited C++ method.
        if kind == "metadata":
            del Metadata.handle_metadata
        elif kind == "observer":
            del Observer.handle_buffer
        else:
            del Operator.handle_buffer

    class Downstream(BufferOperator):
        def handle_buffer(self, buffer) -> bool:
            # No queue between the two probes. Both run on the same thread.
            passed.append(calls)
            return True

    sys.unraisablehook = report
    pipeline = Pipeline("probe-errors")
    pipeline.add("videotestsrc", "src", {"num-buffers": 12, "is-live": True})
    pipeline.add("identity", "after").add("fakesink", "sink", {"sync": False})
    if kind == "metadata":
        pipeline.add("nvvideoconvert", "conv")
        pipeline.add("nvstreammux", "mux", {"batch-size": 1, "width": 640, "height": 480})
        pipeline.link("src", "conv").link(("conv", "mux"), ("", "sink_0"))
        pipeline.link("mux", "after", "sink")
        pipeline.attach("mux", Probe("fail", Metadata()))
    else:
        pipeline.link("src", "after", "sink")
        if kind == "observer":
            register_probe("test_observer", Observer)
            pipeline.attach("src", "test_observer", "fail")
        else:
            pipeline.attach("src", Probe("fail", Operator()))
    pipeline.attach("after", Probe("check", Downstream()))
    pipeline.start(lambda message: messages.append(isinstance(message, EOSMessage)))
    pipeline.wait()
    result = dict(errors=errors, calls=calls, passed=passed, eos=sum(messages))
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    run_probe(sys.argv[1], sys.argv[2])
