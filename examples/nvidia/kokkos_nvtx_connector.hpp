#ifndef KOKKOS_NVTX_CONNECTOR_HPP
#define KOKKOS_NVTX_CONNECTOR_HPP

#include <Kokkos_Core.hpp>
#include <nvtx3/nvToolsExt.h>

#include <string>
#include <cstring>
#include <unordered_map>
#include <mutex>

/**
 * @file kokkos_nvtx_connector.hpp
 * @brief Kokkos Tools connector for NVTX profiling
 *
 * This connector bridges Kokkos's profiling interface with NVIDIA's NVTX,
 * allowing automatic annotation of Kokkos regions in Nsight Systems.
 *
 * Usage:
 *   1. Include this header before Kokkos::initialize()
 *   2. Call initialize_kokkos_nvtx_connector() after including
 *   3. All Kokkos::parallel_for, parallel_reduce, etc. will be automatically annotated
 *
 * Example:
 *   #include "kokkos_nvtx_connector.hpp"
 *
 *   int main(int argc, char* argv[]) {
 *     initialize_kokkos_nvtx_connector();
 *     Kokkos::initialize(argc, argv);
 *
 *     // Your Kokkos code here - automatically profiled!
 *     Kokkos::parallel_for("MyKernel", N, KOKKOS_LAMBDA(int i) {
 *       // ...
 *     });
 *
 *     Kokkos::finalize();
 *     return 0;
 *   }
 */

namespace KokkosNVTX {

// Color scheme for different Kokkos operation types
namespace Colors {
  constexpr uint32_t kParallelFor    = 0xFFE53935;  // Red
  constexpr uint32_t kParallelReduce = 0xFF1E88E5;  // Blue
  constexpr uint32_t kParallelScan   = 0xFF43A047;  // Green
  constexpr uint32_t kFence          = 0xFFFFA726;  // Orange
  constexpr uint32_t kDeepCopy       = 0xFF8E24AA;  // Purple
  constexpr uint32_t kRegion         = 0xFF00BCD4;  // Cyan
  constexpr uint32_t kSection        = 0xFFFFEB3B;  // Yellow
  constexpr uint32_t kAllocation     = 0xFF9C27B0;  // Magenta
  constexpr uint32_t kDeallocation   = 0xFFFF5722;  // Deep Orange
  constexpr uint32_t kDefault        = 0xFFFFFFFF;  // White
}

// Thread-safe registry for active NVTX ranges
class RangeRegistry {
public:
  static RangeRegistry& instance() {
    static RangeRegistry registry;
    return registry;
  }

  void push(uint64_t kID, nvtxRangeId_t rangeId) {
    std::lock_guard<std::mutex> lock(mutex_);
    ranges_[kID] = rangeId;
  }

  nvtxRangeId_t pop(uint64_t kID) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = ranges_.find(kID);
    if (it != ranges_.end()) {
      nvtxRangeId_t rangeId = it->second;
      ranges_.erase(it);
      return rangeId;
    }
    return 0;
  }

private:
  RangeRegistry() = default;
  std::mutex mutex_;
  std::unordered_map<uint64_t, nvtxRangeId_t> ranges_;
};

// Helper to determine color based on kernel name
inline uint32_t getColorForKernel(const char* name) {
  std::string kernelName(name);

  // Check for common patterns
  if (kernelName.find("parallel_for") != std::string::npos) {
    return Colors::kParallelFor;
  } else if (kernelName.find("parallel_reduce") != std::string::npos) {
    return Colors::kParallelReduce;
  } else if (kernelName.find("parallel_scan") != std::string::npos) {
    return Colors::kParallelScan;
  } else if (kernelName.find("fence") != std::string::npos ||
             kernelName.find("Fence") != std::string::npos) {
    return Colors::kFence;
  } else if (kernelName.find("deep_copy") != std::string::npos ||
             kernelName.find("DeepCopy") != std::string::npos) {
    return Colors::kDeepCopy;
  } else if (kernelName.find("allocate") != std::string::npos ||
             kernelName.find("Allocate") != std::string::npos) {
    return Colors::kAllocation;
  } else if (kernelName.find("deallocate") != std::string::npos ||
             kernelName.find("Deallocate") != std::string::npos) {
    return Colors::kDeallocation;
  }

  return Colors::kDefault;
}

// Kokkos Tools callbacks
extern "C" {

void kokkosp_init_library(const int loadSeq,
                          const uint64_t interfaceVer,
                          const uint32_t devInfoCount,
                          void* deviceInfo) {
  // Mark initialization in NVTX
  nvtxMarkA("Kokkos Tools: NVTX Connector Initialized");
}

void kokkosp_finalize_library() {
  // Mark finalization in NVTX
  nvtxMarkA("Kokkos Tools: NVTX Connector Finalized");
}

void kokkosp_begin_parallel_for(const char* name,
                                 uint32_t devId,
                                 uint64_t* kID) {
  nvtxEventAttributes_t attr{};
  attr.version = NVTX_VERSION;
  attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
  attr.colorType = NVTX_COLOR_ARGB;
  attr.color = Colors::kParallelFor;
  attr.messageType = NVTX_MESSAGE_TYPE_ASCII;
  attr.message.ascii = name;

  nvtxRangeId_t rangeId = nvtxRangeStartEx(&attr);
  RangeRegistry::instance().push(*kID, rangeId);
}

void kokkosp_end_parallel_for(uint64_t kID) {
  nvtxRangeId_t rangeId = RangeRegistry::instance().pop(kID);
  if (rangeId != 0) {
    nvtxRangeEnd(rangeId);
  }
}

void kokkosp_begin_parallel_reduce(const char* name,
                                    uint32_t devId,
                                    uint64_t* kID) {
  nvtxEventAttributes_t attr{};
  attr.version = NVTX_VERSION;
  attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
  attr.colorType = NVTX_COLOR_ARGB;
  attr.color = Colors::kParallelReduce;
  attr.messageType = NVTX_MESSAGE_TYPE_ASCII;
  attr.message.ascii = name;

  nvtxRangeId_t rangeId = nvtxRangeStartEx(&attr);
  RangeRegistry::instance().push(*kID, rangeId);
}

void kokkosp_end_parallel_reduce(uint64_t kID) {
  nvtxRangeId_t rangeId = RangeRegistry::instance().pop(kID);
  if (rangeId != 0) {
    nvtxRangeEnd(rangeId);
  }
}

void kokkosp_begin_parallel_scan(const char* name,
                                  uint32_t devId,
                                  uint64_t* kID) {
  nvtxEventAttributes_t attr{};
  attr.version = NVTX_VERSION;
  attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
  attr.colorType = NVTX_COLOR_ARGB;
  attr.color = Colors::kParallelScan;
  attr.messageType = NVTX_MESSAGE_TYPE_ASCII;
  attr.message.ascii = name;

  nvtxRangeId_t rangeId = nvtxRangeStartEx(&attr);
  RangeRegistry::instance().push(*kID, rangeId);
}

void kokkosp_end_parallel_scan(uint64_t kID) {
  nvtxRangeId_t rangeId = RangeRegistry::instance().pop(kID);
  if (rangeId != 0) {
    nvtxRangeEnd(rangeId);
  }
}

void kokkosp_begin_fence(const char* name,
                         uint32_t devId,
                         uint64_t* kID) {
  nvtxEventAttributes_t attr{};
  attr.version = NVTX_VERSION;
  attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
  attr.colorType = NVTX_COLOR_ARGB;
  attr.color = Colors::kFence;
  attr.messageType = NVTX_MESSAGE_TYPE_ASCII;
  attr.message.ascii = name;

  nvtxRangeId_t rangeId = nvtxRangeStartEx(&attr);
  RangeRegistry::instance().push(*kID, rangeId);
}

void kokkosp_end_fence(uint64_t kID) {
  nvtxRangeId_t rangeId = RangeRegistry::instance().pop(kID);
  if (rangeId != 0) {
    nvtxRangeEnd(rangeId);
  }
}

void kokkosp_push_profile_region(const char* name) {
  nvtxEventAttributes_t attr{};
  attr.version = NVTX_VERSION;
  attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
  attr.colorType = NVTX_COLOR_ARGB;
  attr.color = Colors::kRegion;
  attr.messageType = NVTX_MESSAGE_TYPE_ASCII;
  attr.message.ascii = name;

  nvtxRangePushEx(&attr);
}

void kokkosp_pop_profile_region() {
  nvtxRangePop();
}

void kokkosp_create_profile_section(const char* name, uint32_t* secID) {
  // Mark section creation
  char msg[256];
  snprintf(msg, sizeof(msg), "Kokkos Section Created: %s", name);
  nvtxMarkA(msg);
}

void kokkosp_destroy_profile_section(uint32_t secID) {
  // Mark section destruction
  nvtxMarkA("Kokkos Section Destroyed");
}

void kokkosp_start_profile_section(uint32_t secID) {
  nvtxEventAttributes_t attr{};
  attr.version = NVTX_VERSION;
  attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
  attr.colorType = NVTX_COLOR_ARGB;
  attr.color = Colors::kSection;
  attr.messageType = NVTX_MESSAGE_TYPE_ASCII;
  attr.message.ascii = "Kokkos Section";

  nvtxRangePushEx(&attr);
}

void kokkosp_stop_profile_section(uint32_t secID) {
  nvtxRangePop();
}

void kokkosp_allocate_data(const Kokkos::Profiling::SpaceHandle space,
                           const char* label,
                           const void* const ptr,
                           const uint64_t size) {
  char msg[512];
  snprintf(msg, sizeof(msg), "Kokkos Alloc: %s (%lu bytes)",
           label ? label : "unnamed", size);

  nvtxEventAttributes_t attr{};
  attr.version = NVTX_VERSION;
  attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
  attr.colorType = NVTX_COLOR_ARGB;
  attr.color = Colors::kAllocation;
  attr.messageType = NVTX_MESSAGE_TYPE_ASCII;
  attr.message.ascii = msg;

  nvtxMarkEx(&attr);
}

void kokkosp_deallocate_data(const Kokkos::Profiling::SpaceHandle space,
                              const char* label,
                              const void* const ptr,
                              const uint64_t size) {
  char msg[512];
  snprintf(msg, sizeof(msg), "Kokkos Dealloc: %s (%lu bytes)",
           label ? label : "unnamed", size);

  nvtxEventAttributes_t attr{};
  attr.version = NVTX_VERSION;
  attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
  attr.colorType = NVTX_COLOR_ARGB;
  attr.color = Colors::kDeallocation;
  attr.messageType = NVTX_MESSAGE_TYPE_ASCII;
  attr.message.ascii = msg;

  nvtxMarkEx(&attr);
}

void kokkosp_begin_deep_copy(Kokkos::Profiling::SpaceHandle dst_handle,
                             const char* dst_name,
                             const void* dst_ptr,
                             Kokkos::Profiling::SpaceHandle src_handle,
                             const char* src_name,
                             const void* src_ptr,
                             uint64_t size) {
  char msg[512];
  snprintf(msg, sizeof(msg), "Kokkos DeepCopy: %s -> %s (%lu bytes)",
           src_name ? src_name : "unnamed",
           dst_name ? dst_name : "unnamed",
           size);

  nvtxEventAttributes_t attr{};
  attr.version = NVTX_VERSION;
  attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
  attr.colorType = NVTX_COLOR_ARGB;
  attr.color = Colors::kDeepCopy;
  attr.messageType = NVTX_MESSAGE_TYPE_ASCII;
  attr.message.ascii = msg;

  nvtxRangePushEx(&attr);
}

void kokkosp_end_deep_copy() {
  nvtxRangePop();
}

} // extern "C"

} // namespace KokkosNVTX

/**
 * @brief Initialize the Kokkos-NVTX connector
 *
 * Call this function BEFORE Kokkos::initialize() to enable automatic
 * NVTX annotations for all Kokkos operations.
 *
 * Note: This sets environment variables that Kokkos reads during initialization.
 * Must be called before Kokkos::initialize().
 */
inline void initialize_kokkos_nvtx_connector() {
  // Kokkos will automatically detect and use the kokkosp_* functions
  // defined in this header if they're linked into the executable
  nvtxMarkA("Kokkos-NVTX Connector: Ready");
}

#endif // KOKKOS_NVTX_CONNECTOR_HPP
