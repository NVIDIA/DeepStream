# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Round-trip object labels on one synthetic frame through the Python binding."""

from pyservicemaker import BatchMetadataOperator, Pipeline, Probe


class LabelProbe(BatchMetadataOperator):
    def __init__(self, labels: list[str]) -> None:
        super().__init__()
        self.labels = labels
        self.results = []

    def handle_metadata(self, batch_meta) -> bool:
        for frame in batch_meta.frame_items:
            obj = batch_meta.acquire_object_meta()
            frame.append(obj)
            for label in self.labels:
                obj.label = label
                try:
                    self.results.append(obj.label)
                except UnicodeDecodeError as error:
                    # Report decoding failures on the pytest thread.
                    self.results.append(str(error))
        return True


def check_labels(cases: list[tuple[str, str]]) -> None:
    probe = LabelProbe([label for label, _ in cases])
    pipeline = Pipeline("object-label-test")
    pipeline.add("nvvideotestsrc", "src", {"num-buffers": 1})
    pipeline.add("nvstreammux", "mux", {"batch-size": 1, "width": 320, "height": 240})
    pipeline.add("fakesink", "sink", {"sync": False})
    pipeline.link(("src", "mux"), ("", "sink_%u")).link("mux", "sink")
    pipeline.attach("mux", Probe("labels", probe)).start().wait()
    assert probe.results == [expected for _, expected in cases]


def test_object_label_round_trip() -> None:
    check_labels([
        ("", ""),
        ("car", "car"),
        ("v" * 126, "v" * 126),
        ("v" * 127, "v" * 127),
        ("bus", "bus"),
        ("cat\0dog", "cat"),
        ("वाहन", "वाहन"),
        ("行人", "行人"),
        ("café", "café"),
        ("a" * 124 + "車", "a" * 124 + "車"),
        ("", ""),
    ])


def test_object_label_truncation() -> None:
    # The 128-byte field includes the terminating NUL. Exercise a complete
    # prefix and each UTF-8 character width that can cross the boundary.
    check_labels([
        ("v" * 128, "v" * 127),
        ("v" * 300, "v" * 127),
        ("bus", "bus"),
        ("a" * 124 + "車x", "a" * 124 + "車"),
        ("a" * 126 + "é", "a" * 126),
        ("a" * 125 + "車", "a" * 125),
        ("a" * 124 + "🚗", "a" * 124),
        ("車" * 45, "車" * 42),
        # "वाहन" has four code points (12 bytes), so two more fit after ten words.
        ("वाहन" * 11, "वाहन" * 10 + "वा"),
        ("🚗" * 32, "🚗" * 31),
    ])
