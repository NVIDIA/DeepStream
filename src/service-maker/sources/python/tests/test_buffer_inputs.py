# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the Python Buffer constructor and appsrc end of stream."""

import numpy as np
import pytest

from pyservicemaker import Buffer, BufferProvider, EOSMessage, Feeder, Pipeline


@pytest.fixture
def pipeline():
    # Pipeline initializes GStreamer before any buffer allocation.
    return Pipeline("byte-source")


@pytest.mark.parametrize("kind", ["list", "bytes", "numpy", "bytearray", "memoryview", "strided"])
def test_byte_payload_reaches_sink(pipeline, tmp_path, kind):
    raw = b"\x00\xff\x80\x11\x05\x01"
    array = np.frombuffer(raw, dtype=np.uint8).copy()
    inputs = {
        "list": list(raw),
        "bytes": raw,
        "numpy": array,
        "bytearray": bytearray(raw),
        "memoryview": memoryview(array),
        "strided": array.reshape(2, 3).T[::-1],
    }
    data = inputs[kind]
    expected = bytes(data)
    first = Buffer(data)
    second = Buffer(data=data)
    assert first.batch_size == second.batch_size == 1

    # A copy must survive reuse of the producer's memory.
    array.fill(0)
    if kind == "bytearray":
        data[:] = b"\x00" * len(data)

    class Source(BufferProvider):
        def __init__(self):
            super().__init__()
            self.packets = iter([first, second])

        def generate(self, size):
            packet = next(self.packets, None)
            return Buffer() if packet is None else packet

    output = tmp_path / "payload.bin"
    eos = []
    pipeline.add("appsrc", "src").add("filesink", "sink", {"location": str(output), "sync": False})
    pipeline.link("src", "sink")
    pipeline.attach("src", Feeder("feed", Source()), tips="need-data/enough-data")
    pipeline.start(lambda message: eos.append(isinstance(message, EOSMessage))).wait()
    assert sum(eos) == 1
    assert output.read_bytes() == expected * 2


def test_zero_length_data_is_not_end_of_stream(pipeline):
    assert Buffer().batch_size == 0
    assert Buffer(b"").batch_size == Buffer([]).batch_size == 1
    assert Buffer(np.empty(0, dtype=np.uint8)).batch_size == 1


@pytest.mark.parametrize("value", [None, object(), "text", [-1], [256], np.array([1.2], dtype=np.float32)])
def test_invalid_data_raises(pipeline, value):
    with pytest.raises(TypeError):
        Buffer(value)


def test_invalid_gst_input_raises(pipeline):
    with pytest.raises(TypeError):
        Buffer(gst_buffer=b"not a Gst.Buffer")


def test_gst_buffer_retains_native_reference(pipeline):
    gi = pytest.importorskip("gi")
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)
    original = Gst.Buffer.new_allocate(None, 8, None)
    original.pts = 42000
    positional = Buffer(original)
    named = Buffer(gst_buffer=original)
    del original
    assert positional.timestamp == named.timestamp == 42000
