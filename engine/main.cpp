#include <cstdio>
#include <filesystem>
#include <string>

#include "platform/linux/linux_platform.hpp"
#include "runtime.hpp"

// Entry point. Usage: lbp3-boot <data-root> [boot-file]
int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: lbp3-boot <data-root> [boot-file]\n");
        return 2;
    }
    const std::string boot_file = argc > 2 ? argv[2] : "boot.txt";
    lbp3::LinuxPlatform platform{std::filesystem::path(argv[1])};
    // Game heap ceiling from docs/BUDGET.md.
    lbp3::Runtime runtime(platform, 96u * 1024u * 1024u);
    return lbp3::run_boot(runtime, boot_file);
}
