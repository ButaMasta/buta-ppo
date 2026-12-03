// buta-ppo/src/platform/process_linux.cpp
#include "platform/process.hpp"

#include <unistd.h>

#include <csignal>
#include <cstdio>
#include <iostream>
#include <iterator>

namespace buta_ppo::platform {

namespace {

// Lock-free, so the signal handler may read it.
std::atomic<std::atomic<bool>*> stop_flag{nullptr};

void handle_stop_signal(int) {
    if (std::atomic<bool>* flag = stop_flag.load(std::memory_order_relaxed)) {
        flag->store(true, std::memory_order_relaxed);
    }
}

} // namespace

void install_stop_handler(std::atomic<bool>& flag) {
    stop_flag.store(&flag);
    std::signal(SIGINT, handle_stop_signal);
    std::signal(SIGTERM, handle_stop_signal);
}

bool stdin_is_terminal() {
    return isatty(STDIN_FILENO);
}

bool read_terminal_line(std::string& line) {
    // std::signal's handlers restart a read they interrupt, so Ctrl+C at a prompt would only take effect after Enter.
    // For this one read the stop signals interrupt it instead. Not for the whole run: elsewhere, an interrupted read or
    // write would fail instead of carrying on.
    constexpr int SIGNALS[] = {SIGINT, SIGTERM};
    struct sigaction previous[std::size(SIGNALS)];
    for (size_t i = 0; i < std::size(SIGNALS); i++) {
        sigaction(SIGNALS[i], nullptr, &previous[i]);
        struct sigaction interrupting = previous[i];
        interrupting.sa_flags &= ~SA_RESTART;
        sigaction(SIGNALS[i], &interrupting, nullptr);
    }
    const bool read = static_cast<bool>(std::getline(std::cin, line));
    for (size_t i = 0; i < std::size(SIGNALS); i++) {
        sigaction(SIGNALS[i], &previous[i], nullptr);
    }
    if (!read) {
        std::cin.clear();
        std::clearerr(stdin);
    }
    return read;
}

void reduce_power_throttling() {}

void disable_priority_boost() {}

} // namespace buta_ppo::platform
