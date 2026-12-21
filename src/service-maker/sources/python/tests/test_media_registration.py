# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Exercise callbacks that race with dynamic media source registration."""

from concurrent.futures import ThreadPoolExecutor, wait
import queue
import threading
from unittest.mock import Mock

import pytest

from pyservicemaker.utils import MediaChunk, MediaExtractor, SourceManager


@pytest.mark.parametrize("case", ["first", "pending", "eos_only"])
def test_callback_during_append(monkeypatch, case):
    started = threading.Event()
    delivery = None

    def deliver():
        started.set()
        if case != "eos_only":
            buffer = Mock(timestamp=100)
            buffer.get_chunk_id.return_value = 0
            retriever.consume(buffer)
        return retriever.finish_chunk(0)

    def add_source(manager, source):
        nonlocal delivery
        delivery = worker.submit(deliver)
        assert started.wait(timeout=5)
        # Model a slow return from the native call. An unprotected callback
        # can finish here, before append has received the source ID.
        wait([delivery], timeout=0.1)
        return 0

    monkeypatch.setattr(SourceManager, "add_source", add_source)
    with MediaExtractor(n_thread=1) as extractor, ThreadPoolExecutor(max_workers=1) as worker:
        retriever = extractor._retrievers[0]
        if case == "pending":
            previous = MediaChunk("previous.mp4")
            previous.id = 1
            previous_q = queue.Queue()
            retriever.add_chunk(previous, previous_q)

        q = extractor.append(MediaChunk("clip.mp4"))
        assert delivery.result(timeout=5) is True
        if case == "pending":
            assert previous_q.get_nowait() is None
            assert previous_q.empty()
        if case != "eos_only":
            assert q.get_nowait().timestamp == 100
        assert q.get_nowait() is None
        assert q.empty()


@pytest.mark.parametrize("failure", [-1, RuntimeError("registration failed")])
def test_failed_append_leaves_no_pending_chunk(monkeypatch, failure):
    def add_source(manager, source):
        if isinstance(failure, Exception):
            raise failure
        return failure

    monkeypatch.setattr(SourceManager, "add_source", add_source)
    with MediaExtractor(n_thread=1) as extractor:
        with pytest.raises(RuntimeError):
            extractor.append(MediaChunk("clip.mp4"))
        retriever = extractor._retrievers[0]
        assert not retriever._chunks
        assert not retriever._queues
