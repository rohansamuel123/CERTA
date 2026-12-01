#pragma once
#include <cstdint>

#ifdef _WIN32
#define CERTA_EXPORT extern "C" __declspec(dllexport)
#else
#define CERTA_EXPORT extern "C" __attribute__((visibility("default")))
#endif

struct Csr {
    const std::int32_t* rows;
    const std::int32_t* cols;
    const void* data;
};

