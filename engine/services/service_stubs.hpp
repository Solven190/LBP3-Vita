#pragma once

#include <cstddef>
#include <cstdint>

#include "guest/ppu_state.hpp"
#include "kernel/kernel.hpp"

namespace lbp3::guest::services {

// One imported function entry bound to a generated stub. The service
// key is the library name plus the numeric NID; no service name is
// invented from the number.
struct ServiceStub {
    const char* library;
    std::uint32_t nid;
    const char* service;
    std::uint64_t entry;
    std::int64_t (*call)(Kernel& kernel, PpuState& state,
                         GuestMemory& memory);
};

// Variable and TLS imports are recorded, never faked as callable
// services.
struct UnsupportedImport {
    const char* kind;
    const char* library;
    std::uint32_t nid;
    std::uint64_t entry;
    const char* reason;
};

extern const ServiceStub kServiceStubs[];
extern const std::size_t kServiceStubCount;
extern const UnsupportedImport kUnsupportedImports[];
extern const std::size_t kUnsupportedImportCount;

const ServiceStub* find_service_stub(std::uint64_t entry);

} // namespace lbp3::guest::services
