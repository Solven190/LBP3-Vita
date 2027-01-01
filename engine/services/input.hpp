#pragma once

#include "kernel/log.hpp"
#include "platform/platform.hpp"

namespace lbp3 {

// cellPad-shaped input service. No pad is reported as no pad.
class InputService {
public:
    InputService(Platform& platform, Log& log) : platform_(platform), log_(log) {}

    PadState poll() {
        PadState state = platform_.poll_pad();
        if (!state.connected && !reported_missing_) {
            reported_missing_ = true;
            log_.warn("cellPad", "no_pad", "platform reports no connected pad");
        }
        return state;
    }

private:
    Platform& platform_;
    Log& log_;
    bool reported_missing_ = false;
};

} // namespace lbp3
