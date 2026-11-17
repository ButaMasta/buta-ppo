// buta-ppo/src/util/clone_ptr.hpp
#pragma once

#include <memory>
#include <utility>

namespace buta_ppo::util {

/**
 * @brief An owning pointer to a polymorphic object that copies by calling the object's `clone()`.
 *
 * `T` must have a `clone() const` returning `std::unique_ptr<T>`. Structs that hold one (reward entries, metric
 * entries, state setter distributions) can then use the default copy and move instead of writing their own.
 * Like `std::unique_ptr`, a const `ClonePtr` still gives non-const access to the object.
 */
template <typename T>
class ClonePtr {
public:
    ClonePtr() = default;
    // Implicit, so a `std::unique_ptr<T>` (e.g. from a `create_*` factory) converts where a `ClonePtr` is expected.
    ClonePtr(std::unique_ptr<T> ptr) : ptr_(std::move(ptr)) {}

    ClonePtr(const ClonePtr& other) : ptr_(other.ptr_ ? other.ptr_->clone() : nullptr) {}
    ClonePtr& operator=(const ClonePtr& other) { return *this = ClonePtr(other); }
    ClonePtr(ClonePtr&&) noexcept = default;
    ClonePtr& operator=(ClonePtr&&) noexcept = default;

    [[nodiscard]] T* get() const { return ptr_.get(); }
    T& operator*() const { return *ptr_; }
    T* operator->() const { return ptr_.get(); }
    explicit operator bool() const { return ptr_ != nullptr; }

private:
    std::unique_ptr<T> ptr_;
};

} // namespace buta_ppo::util
