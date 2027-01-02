#pragma once

#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "counters/counters.hpp"
#include "guest/guest_memory.hpp"
#include "guest/ppu_state.hpp"
#include "kernel/log.hpp"
#include "platform/platform.hpp"

namespace lbp3 {

// LV2-shaped services the recompiled game will call: threads, time, and a
// registry where a missing service is refused by name, never faked.
class Kernel {
public:
    Kernel(Platform& platform, Log& log, Counters& counters);

    // Threads
    bool spawn(const std::string& name, std::function<void()> work);
    void join_all();

    // Time
    std::uint64_t now_ms() { return platform_.now_ms(); }
    std::uint64_t now_us() { return platform_.now_us(); }
    void sleep_ms(std::uint32_t ms) { platform_.sleep_ms(ms); }

    // Named services. The result is a full guest register width:
    // most services return a 32-bit CELL code, but some (the
    // system-time clock) return a genuine 64-bit value in r3.
    // Returns the handler result, or -1 when refused.
    void register_service(const std::string& name,
                          std::function<std::int64_t()> handler);
    std::int64_t call_service(const std::string& name);

    // Guest services receive the calling thread state and guest
    // memory, so arguments in r3..r10 and out-parameters work.
    using GuestService =
        std::function<std::int64_t(PpuState&, GuestMemory&)>;
    void register_guest_service(const std::string& name,
                                GuestService handler);
    std::int64_t call_service(const std::string& name, PpuState& state,
                              GuestMemory& memory);

    // TLS template from the executable PT_TLS segment, set by the
    // loader; sys_initialize_tls copies it per thread.
    void set_tls_template(std::uint64_t address, std::uint64_t file_size,
                          std::uint64_t virtual_size) {
        tls_address_ = address;
        tls_file_size_ = file_size;
        tls_virtual_size_ = virtual_size;
    }
    std::uint64_t tls_address() const { return tls_address_; }
    std::uint64_t tls_file_size() const { return tls_file_size_; }
    std::uint64_t tls_virtual_size() const { return tls_virtual_size_; }

    // Lightweight mutex registry, keyed by guest control address.
    struct LwMutex {
        std::uint32_t protocol = 0;
        std::uint32_t recursive = 0;
        bool locked = false;
        std::uint32_t recursive_count = 0;
    };
    bool register_lwmutex(std::uint64_t address, LwMutex mutex) {
        lwmutexes_[address] = mutex;
        return true;
    }
    LwMutex* find_lwmutex(std::uint64_t address) {
        const auto it = lwmutexes_.find(address);
        return it == lwmutexes_.end() ? nullptr : &it->second;
    }
    std::size_t lwmutex_count() const { return lwmutexes_.size(); }
    bool erase_lwmutex(std::uint64_t address) {
        return lwmutexes_.erase(address) != 0;
    }

    // Loaded system modules (cellSysmoduleLoadModule): ids
    // recorded as loaded; their functions are served by their
    // own named services, never faked by the load itself.
    bool sysmodule_loaded(std::uint64_t id) const {
        return loaded_sysmodules_.count(id) != 0;
    }
    bool network_initialized() const { return network_initialized_; }
    void set_network_initialized() { network_initialized_ = true; }
    void load_sysmodule(std::uint64_t id) {
        loaded_sysmodules_.insert(id);
    }

    // Memory containers (sys_memory_container_create): an id
    // naming a reserved guest-memory region of a fixed size,
    // from which later allocations are carved.
    struct MemoryContainer {
        std::uint64_t base = 0;
        std::uint64_t size = 0;
        std::uint64_t used = 0;
    };
    std::uint32_t create_memory_container(std::uint64_t base,
                                          std::uint64_t size) {
        const std::uint32_t id = next_container_id_++;
        memory_containers_[id] = {base, size};
        return id;
    }
    const MemoryContainer* memory_container(std::uint32_t id) const {
        const auto it = memory_containers_.find(id);
        return it == memory_containers_.end() ? nullptr : &it->second;
    }
    std::size_t memory_container_count() const {
        return memory_containers_.size();
    }
    // Carve size bytes at the given alignment from a container;
    // returns the guest address, or nothing when the container
    // is unknown or does not have room.
    std::optional<std::uint64_t> allocate_from_container(
        std::uint32_t id, std::uint64_t size,
        std::uint64_t alignment) {
        const auto it = memory_containers_.find(id);
        if (it == memory_containers_.end() || alignment == 0 ||
            (alignment & (alignment - 1)) != 0) {
            return std::nullopt;
        }
        MemoryContainer& container = it->second;
        // Align the guest address itself, not just the offset
        // inside the container.
        const std::uint64_t address =
            (container.base + container.used + alignment - 1) &
            ~(alignment - 1);
        const std::uint64_t offset = address - container.base;
        if (offset > container.size ||
            size > container.size - offset) {
            return std::nullopt;
        }
        container.used = offset + size;
        return container.base + offset;
    }

    // Semaphores (sys_semaphore_create): an id naming a counter
    // with initial and maximum values.
    struct Semaphore {
        std::int64_t value = 0;
        std::int64_t maximum = 0;
    };
    std::uint32_t create_semaphore(std::int64_t initial,
                                   std::int64_t maximum) {
        const std::uint32_t id = next_semaphore_id_++;
        semaphores_[id] = {initial, maximum};
        return id;
    }
    Semaphore* find_semaphore(std::uint32_t id) {
        const auto it = semaphores_.find(id);
        return it == semaphores_.end() ? nullptr : &it->second;
    }
    std::size_t semaphore_count() const { return semaphores_.size(); }
    bool erase_semaphore(std::uint32_t id) {
        return semaphores_.erase(id) != 0;
    }

    void info(const std::string& component,
              const std::string& event, const std::string& detail) {
        log_.info(component, event, detail);
    }

    // Guest PPU threads (sys_ppu_thread_create): created
    // threads are pending until the host dispatcher runs them
    // cooperatively through the runner, with a step budget so
    // a worker loop cannot starve the creating thread. The
    // runner owns chunk dispatch; the kernel owns the records.
    struct GuestThread {
        std::uint32_t id = 0;
        PpuState state;
        bool finished = false;
        bool running = false;
        std::uint64_t exit_code = 0;
        std::uint32_t priority = 0;
    };
    using GuestThreadRunner =
        std::function<void(GuestThread&, GuestMemory&,
                           std::uint64_t)>;
    void set_guest_thread_runner(GuestThreadRunner runner) {
        guest_thread_runner_ = std::move(runner);
    }
    std::uint32_t create_guest_thread(PpuState state) {
        const std::uint32_t id = next_guest_thread_id_++;
        state.thread_id = id;
        guest_threads_.push_back({id, state, false});
        return id;
    }
    GuestThread* find_guest_thread(std::uint32_t id) {
        for (auto& thread : guest_threads_) {
            if (thread.id == id)
                return &thread;
        }
        return nullptr;
    }
    void finish_guest_thread(std::uint32_t id,
                             std::uint64_t exit_code) {
        if (GuestThread* thread = find_guest_thread(id)) {
            thread->finished = true;
            thread->exit_code = exit_code;
        }
    }
    std::size_t guest_thread_count() const {
        return guest_threads_.size();
    }
    // Runs each pending thread once. Returns whether any
    // thread made progress: finished, or consumed its whole
    // step budget without yielding at a wait. A round where
    // every thread yields immediately is a deadlock or idle
    // pool, and callers looping on progress stop there. The
    // runner leaves state.yielded as the wait set it; it is
    // cleared here before each run.
    bool run_pending_guest_threads(GuestMemory& memory,
                                   std::uint64_t step_budget) {
        if (!guest_thread_runner_)
            return false;
        bool progress = false;
        // Index loop: a running thread may create more
        // threads, and a nested scheduling point must not
        // re-enter a thread that is already running.
        for (std::size_t i = 0; i < guest_threads_.size(); ++i) {
            GuestThread& thread = guest_threads_[i];
            if (thread.finished || thread.running)
                continue;
            thread.running = true;
            thread.state.yielded = false;
            guest_thread_runner_(thread, memory, step_budget);
            guest_threads_[i].running = false;
            if (guest_threads_[i].finished ||
                !guest_threads_[i].state.yielded)
                progress = true;
        }
        return progress;
    }

    // System callbacks (cellSysutilRegisterCallback): slot to
    // guest callback descriptor and user data. No system event
    // source exists yet, so check reports none pending.
    struct SysutilCallback {
        std::uint64_t function = 0;
        std::uint64_t userdata = 0;
    };
    void register_sysutil_callback(std::uint64_t slot,
                                   std::uint64_t function,
                                   std::uint64_t userdata) {
        sysutil_callbacks_[slot] = {function, userdata};
    }
    std::size_t sysutil_callback_count() const {
        return sysutil_callbacks_.size();
    }

    // Open guest files (cellFsOpen): a descriptor naming the
    // guest path, open flags and file contents read through
    // the platform data root. Contents are held whole for now;
    // later read/write services will move the offset.
    struct GuestFile {
        std::string path;
        std::uint64_t flags = 0;
        std::vector<std::uint8_t> contents;
        std::uint64_t offset = 0;
    };
    // Reads path under the data root; nothing when missing or
    // escaping it (the platform refuses escapes).
    std::optional<std::vector<std::uint8_t>> read_guest_file(
        const std::string& path) {
        return platform_.read_file(path);
    }
    std::uint32_t register_guest_file(GuestFile file) {
        const std::uint32_t fd = next_guest_fd_++;
        guest_files_[fd] = std::move(file);
        return fd;
    }
    GuestFile* find_guest_file(std::uint32_t fd) {
        const auto it = guest_files_.find(fd);
        return it == guest_files_.end() ? nullptr : &it->second;
    }
    bool erase_guest_file(std::uint32_t fd) {
        return guest_files_.erase(fd) != 0;
    }
    std::size_t guest_file_count() const {
        return guest_files_.size();
    }

    // Graphics context (_cellGcmInitBody): command buffer
    // span and IO region recorded at init. No RSX rendering
    // exists yet; this is the documented setup state only.
    struct GcmContext {
        std::uint64_t context_address = 0;
        std::uint64_t command_begin = 0;
        std::uint64_t command_size = 0;
        std::uint64_t io_address = 0;
        std::uint64_t io_size = 0;
    };
    void set_gcm_context(GcmContext context) {
        gcm_context_ = context;
    }
    const std::optional<GcmContext>& gcm_context() const {
        return gcm_context_;
    }

    // Video output configuration (cellVideoOutConfigure):
    // recorded setup state only; no display hardware yet.
    struct VideoOutConfig {
        std::uint64_t resolution_id = 0;
        std::uint64_t format = 0;
        std::uint64_t aspect = 0;
        std::uint64_t pitch = 0;
    };
    void set_video_out_config(VideoOutConfig config) {
        video_out_config_ = config;
    }
    const std::optional<VideoOutConfig>& video_out_config()
        const {
        return video_out_config_;
    }

    // Flip mode recorded by cellGcmSetFlipMode.
    void set_gcm_flip_mode(std::uint64_t mode) {
        gcm_flip_mode_ = mode;
    }
    std::uint64_t gcm_flip_mode() const { return gcm_flip_mode_; }

    // Tile and display-buffer setup recorded by
    // cellGcmSetTile / cellGcmSetDisplayBuffer; no RSX
    // rendering or scanout is claimed yet.
    struct GcmTile {
        std::uint64_t location = 0;
        std::uint64_t offset = 0;
        std::uint64_t size = 0;
        std::uint64_t pitch = 0;
        std::uint64_t comp = 0;
        std::uint64_t base = 0;
        std::uint64_t bank = 0;
    };
    void set_gcm_tile(std::uint64_t index, GcmTile tile) {
        gcm_tiles_[index] = tile;
    }
    const std::unordered_map<std::uint64_t, GcmTile>&
    gcm_tiles() const {
        return gcm_tiles_;
    }
    struct GcmDisplayBuffer {
        std::uint64_t offset = 0;
        std::uint64_t pitch = 0;
        std::uint64_t width = 0;
        std::uint64_t height = 0;
    };
    void set_gcm_display_buffer(std::uint64_t id,
                                GcmDisplayBuffer buffer) {
        gcm_display_buffers_[id] = buffer;
    }
    const std::unordered_map<std::uint64_t, GcmDisplayBuffer>&
    gcm_display_buffers() const {
        return gcm_display_buffers_;
    }

    // Guest address of the GCM label window (256 labels,
    // 16-byte spaced), allocated on first request.
    std::uint64_t gcm_label_base() const {
        return gcm_label_base_;
    }
    void set_gcm_label_base(std::uint64_t base) {
        gcm_label_base_ = base;
    }

    // VBlank handler descriptor and debug output level
    // recorded by cellGcmSetVBlankHandler /
    // cellGcmSetDebugOutputLevel; no vblank delivery yet.
    void set_gcm_vblank_handler(std::uint64_t handler) {
        gcm_vblank_handler_ = handler;
    }
    std::uint64_t gcm_vblank_handler() const {
        return gcm_vblank_handler_;
    }
    void set_gcm_debug_level(std::uint64_t level) {
        gcm_debug_level_ = level;
    }
    std::uint64_t gcm_debug_level() const {
        return gcm_debug_level_;
    }

    // NP initialisation and manager callback recorded by
    // sceNp2Init / sceNpManagerRegisterCallback; no online
    // or sign-in behaviour is claimed yet.
    void set_np_initialized(bool initialized) {
        np_initialized_ = initialized;
    }
    bool np_initialized() const { return np_initialized_; }
    void set_np_manager_callback(std::uint64_t callback,
                                 std::uint64_t arg) {
        np_manager_callback_ = callback;
        np_manager_callback_arg_ = arg;
    }
    std::uint64_t np_manager_callback() const {
        return np_manager_callback_;
    }

    // Exit handlers recorded by _sys_process_atexitspawn /
    // _sys_process_at_Exitspawn: guest handler descriptors.
    // No exit delivery runs yet.
    void register_atexit_handler(std::uint64_t handler) {
        atexit_handlers_.push_back(handler);
    }
    std::size_t atexit_handler_count() const {
        return atexit_handlers_.size();
    }

    // Content-error dialog requests recorded by
    // cellGameContentErrorDialog: type of the last request
    // and how many were made. No dialog is shown yet.
    void record_content_error_dialog(std::uint64_t type) {
        content_error_dialog_type_ = type;
        ++content_error_dialog_count_;
    }
    std::uint64_t content_error_dialog_count() const {
        return content_error_dialog_count_;
    }

    // Guest directories created by cellFsMkdir in this
    // session, by guest path. The converted data folder's
    // own directories are not modelled yet, so opening one
    // of those is still refused as missing.
    bool create_guest_directory(const std::string& path) {
        return guest_directories_.insert(path).second;
    }
    bool guest_directory_exists(const std::string& path) const {
        return guest_directories_.count(path) != 0;
    }
    std::uint32_t register_guest_directory_handle(
        const std::string& path) {
        const std::uint32_t fd = next_guest_fd_++;
        guest_directory_handles_[fd] = path;
        return fd;
    }
    bool guest_directory_handle_exists(std::uint32_t fd) const {
        return guest_directory_handles_.count(fd) != 0;
    }
    bool erase_guest_directory_handle(std::uint32_t fd) {
        return guest_directory_handles_.erase(fd) != 0;
    }

    // Process exit recorded by sys_process_exit.
    void set_process_exit_code(std::uint64_t code) {
        process_exit_code_ = code;
    }
    std::optional<std::uint64_t> process_exit_code() const {
        return process_exit_code_;
    }

    // Debug exception-handler mask recorded by syscall 988.
    void set_exception_handler_mask(std::uint64_t mask) {
        exception_handler_mask_ = mask;
    }
    std::uint64_t exception_handler_mask() const {
        return exception_handler_mask_;
    }

private:
    Platform& platform_;
    Log& log_;
    Counters& counters_;
    std::vector<std::thread> threads_;
    std::unordered_map<std::string,
                       std::function<std::int64_t()>> services_;
    std::unordered_map<std::string, GuestService> guest_services_;
    std::uint64_t tls_address_ = 0;
    std::uint64_t tls_file_size_ = 0;
    std::uint64_t tls_virtual_size_ = 0;
    std::unordered_map<std::uint64_t, LwMutex> lwmutexes_;
    std::unordered_set<std::uint64_t> loaded_sysmodules_;
    bool network_initialized_ = false;
    std::unordered_map<std::uint32_t, MemoryContainer>
        memory_containers_;
    std::uint32_t next_container_id_ = 1;
    std::unordered_map<std::uint32_t, Semaphore> semaphores_;
    std::uint32_t next_semaphore_id_ = 1;
    std::unordered_map<std::uint64_t, SysutilCallback>
        sysutil_callbacks_;
    // Deque: creating a thread from inside a running thread
    // must not invalidate the running thread's record.
    std::deque<GuestThread> guest_threads_;
    std::uint32_t next_guest_thread_id_ = 2;
    GuestThreadRunner guest_thread_runner_;
    std::uint64_t exception_handler_mask_ = 0;
    std::vector<std::uint64_t> atexit_handlers_;
    std::uint64_t content_error_dialog_type_ = 0;
    std::uint64_t content_error_dialog_count_ = 0;
    std::unordered_set<std::string> guest_directories_;
    std::unordered_map<std::uint32_t, std::string>
        guest_directory_handles_;
    std::optional<std::uint64_t> process_exit_code_;
    std::unordered_map<std::uint32_t, GuestFile> guest_files_;
    std::uint32_t next_guest_fd_ = 3;
    std::optional<GcmContext> gcm_context_;
    std::optional<VideoOutConfig> video_out_config_;
    std::uint64_t gcm_flip_mode_ = 0;
    std::unordered_map<std::uint64_t, GcmTile> gcm_tiles_;
    std::unordered_map<std::uint64_t, GcmDisplayBuffer>
        gcm_display_buffers_;
    std::uint64_t gcm_label_base_ = 0;
    std::uint64_t gcm_vblank_handler_ = 0;
    std::uint64_t gcm_debug_level_ = 0;
    bool np_initialized_ = false;
    std::uint64_t np_manager_callback_ = 0;
    std::uint64_t np_manager_callback_arg_ = 0;
};

} // namespace lbp3
