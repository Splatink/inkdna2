#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ink {

struct Layout { unsigned values, bytes; };

inline Layout layout(unsigned type) {
    switch (type) {
        case 0: return {1,4};      // F32
        case 8: return {32,34};    // Q8_0
        case 12: return {256,144}; // Q4_K
        case 13: return {256,176}; // Q5_K
        case 14: return {256,210}; // Q6_K
        case 16: return {256,66};  // IQ2_XXS
        case 17: return {256,74};  // IQ2_XS
        case 18: return {256,98};  // IQ3_XXS
        case 19: return {256,50};  // IQ1_S
        case 22: return {256,82};  // IQ2_S
        case 23: return {256,136}; // IQ4_XS
        case 30: return {1,2};    // BF16
        case 39: return {32,17};  // MXFP4
        case 40: return {64,36};  // NVFP4
        case 42: return {64,18};  // Q2_0
        default: throw std::runtime_error("Unsupported tensor type " + std::to_string(type));
    }
}

struct Tensor {
    std::vector<uint64_t> shape;
    unsigned type;
    uint64_t offset, row_bytes, bytes;
    const uint8_t *data = nullptr;
};

class Gguf {
    const uint8_t *mapping = nullptr;
    size_t size = 0, cursor = 0;
    struct Field { unsigned type; size_t offset; };
    std::unordered_map<std::string, Field> fields;

    void require(size_t at, size_t n) const {
        if (at > size || n > size - at) throw std::runtime_error("Truncated GGUF");
    }

    template<class T> T read(size_t &at) const {
        require(at, sizeof(T));
        T v;
        std::memcpy(&v, mapping + at, sizeof(v));
        at += sizeof(v);
        return v;
    }

    std::string string(size_t &at) const {
        auto n = read<uint64_t>(at);
        require(at, n);
        std::string result(reinterpret_cast<const char *>(mapping + at), n);
        at += n;
        return result;
    }

    void skip(unsigned type, size_t &at, unsigned depth = 0) const {
        static constexpr unsigned widths[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
        if (type >= std::size(widths) || depth > 1) throw std::runtime_error("Invalid GGUF metadata type");
        if (type == 8) {
            auto n = read<uint64_t>(at);
            require(at, n);
            at += n;
        } else if (type == 9) {
            unsigned inner = read<uint32_t>(at);
            auto n = read<uint64_t>(at);
            if (n > size || inner >= std::size(widths) || inner == 9) throw std::runtime_error("Invalid GGUF array");
            if (widths[inner]) {
                require(at, n * widths[inner]);
                at += n * widths[inner];
            } else {
                for (uint64_t i = 0; i < n; ++i) skip(inner, at, depth + 1);
            }
        } else {
            require(at, widths[type]);
            at += widths[type];
        }
    }

    void parse() {
        if (read<uint32_t>(cursor) != 0x46554747 || read<uint32_t>(cursor) != 3)
            throw std::runtime_error("Expected little-endian GGUF v3");
        auto tensors_count = read<uint64_t>(cursor);
        auto fields_count = read<uint64_t>(cursor);
        for (uint64_t i = 0; i < fields_count; ++i) {
            auto key = string(cursor);
            auto type = read<uint32_t>(cursor);
            if (!fields.emplace(std::move(key), Field{type, cursor}).second)
                throw std::runtime_error("Duplicate GGUF metadata key");
            skip(type, cursor);
        }
        for (uint64_t i = 0; i < tensors_count; ++i) {
            auto name = string(cursor);
            auto dimensions = read<uint32_t>(cursor);
            if (dimensions == 0 || dimensions > 4) throw std::runtime_error("Invalid GGUF tensor rank");
            Tensor t;
            for (unsigned j = 0; j < dimensions; ++j) t.shape.push_back(read<uint64_t>(cursor));
            t.type = read<uint32_t>(cursor);
            t.offset = read<uint64_t>(cursor);
            auto block = layout(t.type);
            if (!t.shape[0] || t.shape[0] % block.values) throw std::runtime_error("Invalid tensor row for " + name);
            t.row_bytes = checked_product(t.shape[0] / block.values, block.bytes);
            t.bytes = t.row_bytes;
            for (unsigned j = 1; j < dimensions; ++j) t.bytes = checked_product(t.bytes, t.shape[j]);
            if (!tensors.emplace(std::move(name), std::move(t)).second)
                throw std::runtime_error("Duplicate GGUF tensor");
        }
        const auto alignment = fields.contains("general.alignment") ? u32("general.alignment") : 32;
        if (!alignment || (alignment & (alignment - 1))) throw std::runtime_error("Invalid GGUF alignment");
        const size_t data_start = (cursor + alignment - 1) & ~(size_t(alignment) - 1);
        require(data_start, 0);
        for (auto &[name, t] : tensors) {
            if (t.offset > size - data_start) throw std::runtime_error("Invalid tensor offset for " + name);
            require(data_start + t.offset, t.bytes);
            t.data = mapping + data_start + t.offset;
        }
    }

    static uint64_t checked_product(uint64_t a, uint64_t b) {
        if (!b || a > std::numeric_limits<uint64_t>::max() / b)
            throw std::runtime_error("Invalid GGUF tensor size");
        return a * b;
    }

    size_t field(const std::string &key, unsigned type) const {
        auto it = fields.find(key);
        if (it == fields.end() || it->second.type != type) throw std::runtime_error("Unsupported metadata field " + key);
        return it->second.offset;
    }

public:
    std::unordered_map<std::string, Tensor> tensors;

    explicit Gguf(const std::filesystem::path &path) {
        int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("Cannot open model " + path.string());
        struct stat info{};
        if (fstat(fd, &info) || info.st_size <= 0) {
            close(fd);
            throw std::runtime_error("Cannot determine GGUF size");
        }
        size = info.st_size;
        void *address = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (address == MAP_FAILED) throw std::runtime_error("Cannot map GGUF");
        mapping = static_cast<const uint8_t *>(address);
        try { parse(); }
        catch (...) { munmap(address, size); throw; }
    }

    ~Gguf() { munmap(const_cast<uint8_t *>(mapping), size); }
    Gguf(const Gguf &) = delete;
    Gguf &operator=(const Gguf &) = delete;

    bool contains(const std::string &key) const { return fields.contains(key); }
    uint32_t u32(const std::string &key) const { auto at = field(key, 4); return read<uint32_t>(at); }
    float f32(const std::string &key) const { auto at = field(key, 6); return read<float>(at); }
    bool boolean(const std::string &key) const { auto at = field(key, 7); return read<uint8_t>(at) != 0; }
    std::string str(const std::string &key) const { auto at = field(key, 8); return string(at); }

    template<class T>
    std::vector<T> array(const std::string &key, unsigned type) const {
        auto at = field(key, 9);
        if (read<uint32_t>(at) != type) throw std::runtime_error("Unsupported array element type for " + key);
        auto count = read<uint64_t>(at);
        std::vector<T> result;
        result.reserve(count);
        for (uint64_t i = 0; i < count; ++i) {
            if constexpr (std::is_same_v<T, std::string>) result.push_back(string(at));
            else result.push_back(read<T>(at));
        }
        return result;
    }

    void inspect() const;
};

} // namespace ink
