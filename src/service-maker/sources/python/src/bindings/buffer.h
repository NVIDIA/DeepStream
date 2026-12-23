/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <data_feeder.hpp>
#include <data_receiver.hpp>
#include <buffer.hpp>
#include "bufferdoc.h"
#include <gst/gst.h>

class BufferProvider_ : public DataFeeder::IDataProvider {
public:
    Buffer read(DataFeeder& feeder, unsigned int size, bool& eos) override {
        Buffer buffer = this->generate(size);
        eos = !buffer;
        return buffer;
    }

    virtual Buffer generate(unsigned int size) = 0;
};

class PyBufferProvider : public BufferProvider_ {
    Buffer generate(unsigned int size) override {
        py::gil_scoped_acquire gil;
        try {
            auto callback = py::get_override(static_cast<BufferProvider_*>(this), "generate");
            if (!callback) {
                PyErr_SetString(PyExc_NotImplementedError, "BufferProvider.generate() must be overridden");
                throw py::error_already_set();
            }
            py::object result = callback(size);
            // Reject invalid results before pybind11 converts them on the feeder thread.
            if (!py::isinstance<Buffer>(result)) {
                PyErr_SetString(PyExc_TypeError, "BufferProvider.generate() must return a Buffer");
                throw py::error_already_set();
            }
            return result.cast<Buffer>();
        } catch (py::error_already_set& error) {
            error.discard_as_unraisable("BufferProvider.generate");
            return Buffer();
        }
    }
};

class Feeder_ : public DataFeeder {
public:
    Feeder_(const string&name, BufferProvider_* provider)
    : DataFeeder(name, provider)
    {}

    void shutdown() {
        DataFeeder::shutdown();
    }

    virtual ~Feeder_() {
        /** relinguish the ownership, never try deleting the python object */
        data_provider_.release();
    }
};

struct FeederDeleter {
    void operator()(Feeder_* feeder) const {
        py::gil_scoped_release release;
        feeder->shutdown();
        delete feeder;
    }
};

class BufferRetriever_ : public DataReceiver::IDataConsumer {
public:
    int consume(DataReceiver& receiver, Buffer buffer) override {
        return this->retrieve(buffer);
    }

    virtual int retrieve(Buffer buffer) = 0;
};

class PyBufferRetriever : public BufferRetriever_ {
    virtual int retrieve(Buffer buffer) {
        PYBIND11_OVERRIDE_PURE_NAME(
            int,
            BufferRetriever_,
            "consume",
            retrieve,
            buffer
        );
    }
};

class Receiver_ : public DataReceiver {
public:
    Receiver_(const string& name, BufferRetriever_* consumer)
    : DataReceiver(name, consumer)
    {}

    virtual ~Receiver_() {
        /** relinguish the ownership, never try deleting the python object */
        data_consumer_.release();
    }
};

// Match byte exporters before the generic Gst.Buffer overload. Copy the
// logical bytes while the Python view is alive, including strided arrays.
static std::unique_ptr<Buffer> buffer_from_bytes(py::buffer data) {
    auto info = data.request();
    if (!info.item_type_is_equivalent_to<uint8_t>()) {
        throw py::type_error("Buffer data must contain unsigned 8-bit elements");
    }

    auto* view = info.view();
    const size_t size = static_cast<size_t>(view->len);
    auto buffer = std::make_unique<Buffer>(size);
    if (!*buffer) {
        throw std::bad_alloc();
    }
    if (size != 0) {
        const size_t written = buffer->write([&](void* dest, size_t capacity) -> size_t {
            if (!dest || capacity < size) return 0;
            return PyBuffer_ToContiguous(dest, view, view->len, 'C') == 0 ? size : 0;
        });
        // Buffer::write must unmap the buffer before an exception escapes.
        if (PyErr_Occurred()) throw py::error_already_set();
        if (written != size) throw std::runtime_error("Failed to copy buffer data");
    }
    return buffer;
}

void module_buffer_bind(py::module &m);

void module_buffer_bind(py::module &m) {
    py::class_<Buffer>(m, "Buffer", pydeepstreamdoc::buffer::BufferDoc::descr)
        .def(py::init<>(), pydeepstreamdoc::buffer::BufferDoc::init_empty)
        .def(py::init(&buffer_from_bytes), pydeepstreamdoc::buffer::BufferDoc::init_buffer, py::arg("data"))
        .def(py::init<vector<uint8_t>>(), pydeepstreamdoc::buffer::BufferDoc::init_bytes, py::arg("data"))
        .def(py::init([](py::object gst_buffer_obj) {
            // Only a real PyGObject Gst.Buffer provides the native pointer
            // through its hash. A matching Python class name is insufficient.
            auto gst = py::module_::import("sys").attr("modules").attr("get")("gi.repository.Gst");
            if (gst.is_none() || !py::type::of(gst_buffer_obj).is(gst.attr("Buffer"))) {
                throw py::type_error("Expected byte data or a Gst.Buffer");
            }
            auto* buffer = reinterpret_cast<OpaqueBuffer*>(py::hash(gst_buffer_obj));
            return std::make_unique<Buffer>(buffer);
        }), pydeepstreamdoc::buffer::BufferDoc::init_gst_buffer, py::arg("gst_buffer"))
        .def_property_readonly("batch_size", &Buffer::batchSize)
        .def_property_readonly("batch_meta", [](Buffer& self) {
            return self.getBatchMetadata();
        })
        .def_property_readonly("timestamp", &Buffer::timestamp)
        .def("measure_latency", [](Buffer& self) {
            py::list result;
            for (auto& l : self.measureLatency()) {
                py::dict entry;
                entry["source_id"] = l.source_id;
                entry["frame_num"] = l.frame_num;
                entry["latency"]   = l.latency;
                result.append(entry);
            }
            return result;
        })
        .def("get_chunk_id", [](Buffer& self, unsigned int id) {
            return self.chunkId(id);
        }, pydeepstreamdoc::buffer::BufferDoc::get_chunk_id)
        .def("extract", [](Buffer& self, unsigned int id) {
            auto* tensor = self.extract(id);
            return tensor ? make_unique<TensorWrapper>(tensor) : nullptr;
        },
        py::call_guard<py::gil_scoped_release>(),
        pydeepstreamdoc::buffer::BufferDoc::extract, py::arg("batch_id")
        )
        .def("__repr__", [](Buffer& self) {
            return "Buffer(batch_size=" + std::to_string(self.batchSize()) + 
                ", batch_meta=" + py::repr(py::cast(self.getBatchMetadata())).cast<std::string>() +
                ", timestamp=" + std::to_string(self.timestamp()) + ")";
        });
    py::class_<Feeder_, std::unique_ptr<Feeder_, FeederDeleter>>(m, "Feeder", pydeepstreamdoc::buffer::FeederDoc::descr)
        .def(py::init<const string&, BufferProvider_*>(), py::keep_alive<1, 3>(), pydeepstreamdoc::buffer::FeederDoc::init, py::arg("name"), py::arg("provider"));
    py::class_<BufferProvider_, PyBufferProvider>(m, "BufferProvider", pydeepstreamdoc::buffer::BufferProviderDoc::descr)
        .def(py::init<>(), pydeepstreamdoc::buffer::BufferProviderDoc::init)
        .def("generate", &BufferProvider_::generate, pydeepstreamdoc::buffer::BufferProviderDoc::generate);
    py::class_<Receiver_>(m, "Receiver", pydeepstreamdoc::buffer::ReceiverDoc::descr)
        .def(py::init<const string&, BufferRetriever_*>(), py::keep_alive<1, 3>(),  pydeepstreamdoc::buffer::ReceiverDoc::init, py::arg("name"), py::arg("retriever"));
    py::class_<BufferRetriever_, PyBufferRetriever>(m, "BufferRetriever", pydeepstreamdoc::buffer::BufferRetrieverDoc::descr)
        .def(py::init<>(), pydeepstreamdoc::buffer::BufferRetrieverDoc::init)
        .def("consume", &BufferRetriever_::retrieve, pydeepstreamdoc::buffer::BufferRetrieverDoc::consume);
}