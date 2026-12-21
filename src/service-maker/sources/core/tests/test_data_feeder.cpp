// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "data_feeder.hpp"

#include <gst/app/gstappsrc.h>

#include <future>
#include <iostream>

using namespace deepstream;

namespace {

class TestFeeder final : public DataFeeder {
 public:
  using DataFeeder::DataFeeder;
  using DataFeeder::shutdown;
};

class DelayedProvider final : public DataFeeder::IDataProvider {
 public:
  explicit DelayedProvider(bool send_eos) : send_eos_(send_eos) {}

  Buffer read(DataFeeder&, unsigned int size, bool& eos) override {
    entered.set_value();
    resume.get_future().wait();
    eos = send_eos_;
    return eos ? Buffer() : Buffer(size);
  }

  std::promise<void> entered;
  std::promise<void> resume;

 private:
  bool send_eos_;
};

bool check_late_read(bool eos) {
  // Keep an independent appsrc alive and writable across shutdown. A pipeline
  // transitioning to NULL would flush its source and hide a late push.
  GstElement* source = gst_element_factory_make("appsrc", nullptr);
  if (!source) {
    std::cerr << "Failed to create appsrc\n";
    return false;
  }

  auto* provider = new DelayedProvider(eos);
  TestFeeder feeder("test", provider);
  // Drive doFeed separately so shutdown can join the idle worker while read
  // is blocked. This fixes the order without depending on a timer.
  auto pending = std::async(std::launch::async, [&] { return feeder.doFeed(source, 16); });
  provider->entered.get_future().wait();
  feeder.shutdown();
  provider->resume.set_value();
  const bool fed = pending.get();

  auto* appsrc = GST_APP_SRC(source);
  const auto queued = gst_app_src_get_current_level_buffers(appsrc);
  // A late EOS leaves the queue empty but rejects the next buffer.
  const auto probe = gst_app_src_push_buffer(appsrc, gst_buffer_new_allocate(nullptr, 1, nullptr));
  gst_object_unref(source);
  if (fed || queued != 0 || probe != GST_FLOW_OK) {
    std::cerr << "Late " << (eos ? "EOS" : "buffer") << " returned " << fed
              << ", queued " << queued << ", probe " << gst_flow_get_name(probe) << '\n';
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  gst_init(&argc, &argv);
  const bool data_ok = check_late_read(false);
  const bool eos_ok = check_late_read(true);
  return data_ok && eos_ok ? 0 : 1;
}
