#pragma once

// https://github.com/nmslib/hnswlib/pull/508
// This allows others to provide their own error stream (e.g. RcppHNSW)
#ifndef HNSWLIB_ERR_OVERRIDE
  #define HNSWERR std::cerr
#else
  #define HNSWERR HNSWLIB_ERR_OVERRIDE
#endif

#ifndef NO_MANUAL_VECTORIZATION
#if (defined(__SSE__) || _M_IX86_FP > 0 || defined(_M_AMD64) || defined(_M_X64))
#define USE_SSE
#ifdef __AVX__
#define USE_AVX
#ifdef __AVX512F__
#define USE_AVX512
#endif
#endif
#endif
#endif

#if defined(USE_AVX) || defined(USE_SSE)
#ifdef _MSC_VER
#include <intrin.h>
#include <stdexcept>
static void cpuid(int32_t out[4], int32_t eax, int32_t ecx) {
    __cpuidex(out, eax, ecx);
}
static __int64 xgetbv(unsigned int x) {
    return _xgetbv(x);
}
#else
#include <x86intrin.h>
#include <cpuid.h>
#include <stdint.h>
static void cpuid(int32_t cpuInfo[4], int32_t eax, int32_t ecx) {
    __cpuid_count(eax, ecx, cpuInfo[0], cpuInfo[1], cpuInfo[2], cpuInfo[3]);
}
static uint64_t xgetbv(unsigned int index) {
    uint32_t eax, edx;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(index));
    return ((uint64_t)edx << 32) | eax;
}
#endif

#if defined(USE_AVX512)
#include <immintrin.h>
#endif

#if defined(__GNUC__)
#define PORTABLE_ALIGN32 __attribute__((aligned(32)))
#define PORTABLE_ALIGN64 __attribute__((aligned(64)))
#else
#define PORTABLE_ALIGN32 __declspec(align(32))
#define PORTABLE_ALIGN64 __declspec(align(64))
#endif

// Adapted from https://github.com/Mysticial/FeatureDetector
#define _XCR_XFEATURE_ENABLED_MASK  0

static bool AVXCapable() {
    int cpuInfo[4];

    // CPU support
    cpuid(cpuInfo, 0, 0);
    int nIds = cpuInfo[0];

    bool HW_AVX = false;
    if (nIds >= 0x00000001) {
        cpuid(cpuInfo, 0x00000001, 0);
        HW_AVX = (cpuInfo[2] & ((int)1 << 28)) != 0;
    }

    // OS support
    cpuid(cpuInfo, 1, 0);

    bool osUsesXSAVE_XRSTORE = (cpuInfo[2] & (1 << 27)) != 0;
    bool cpuAVXSuport = (cpuInfo[2] & (1 << 28)) != 0;

    bool avxSupported = false;
    if (osUsesXSAVE_XRSTORE && cpuAVXSuport) {
        uint64_t xcrFeatureMask = xgetbv(_XCR_XFEATURE_ENABLED_MASK);
        avxSupported = (xcrFeatureMask & 0x6) == 0x6;
    }
    return HW_AVX && avxSupported;
}

static bool AVX512Capable() {
    if (!AVXCapable()) return false;

    int cpuInfo[4];

    // CPU support
    cpuid(cpuInfo, 0, 0);
    int nIds = cpuInfo[0];

    bool HW_AVX512F = false;
    if (nIds >= 0x00000007) {  //  AVX512 Foundation
        cpuid(cpuInfo, 0x00000007, 0);
        HW_AVX512F = (cpuInfo[1] & ((int)1 << 16)) != 0;
    }

    // OS support
    cpuid(cpuInfo, 1, 0);

    bool osUsesXSAVE_XRSTORE = (cpuInfo[2] & (1 << 27)) != 0;
    bool cpuAVXSuport = (cpuInfo[2] & (1 << 28)) != 0;

    bool avx512Supported = false;
    if (osUsesXSAVE_XRSTORE && cpuAVXSuport) {
        uint64_t xcrFeatureMask = xgetbv(_XCR_XFEATURE_ENABLED_MASK);
        avx512Supported = (xcrFeatureMask & 0xe6) == 0xe6;
    }
    return HW_AVX512F && avx512Supported;
}
#endif

#include <queue>
#include <vector>
#include <iostream>
#include <string.h>
#include <algorithm>
#include <cmath>
#include <numeric>

namespace hnswlib {
typedef size_t labeltype;

struct Heuristic2Statistics {
    size_t count = 0;
    double before_avg = 0.0;
    double before_median = 0.0;
    size_t before_min = 0;
    size_t before_max = 0;
    double before_stddev = 0.0;
    double after_avg = 0.0;
    double after_median = 0.0;
    size_t after_min = 0;
    size_t after_max = 0;
    double after_stddev = 0.0;

    static Heuristic2Statistics compute(const std::vector<std::pair<size_t, size_t>>& sizes) {
        Heuristic2Statistics stats;
        stats.count = sizes.size();
        if (stats.count == 0) {
            return stats;
        }

        // Extract before and after values
        std::vector<size_t> before_values;
        std::vector<size_t> after_values;
        before_values.reserve(stats.count);
        after_values.reserve(stats.count);
        for (const auto& p : sizes) {
            before_values.push_back(p.first);
            after_values.push_back(p.second);
        }

        // Compute statistics for "before" values
        if (!before_values.empty()) {
            std::sort(before_values.begin(), before_values.end());
            stats.before_min = before_values.front();
            stats.before_max = before_values.back();
            stats.before_avg = std::accumulate(before_values.begin(), before_values.end(), 0.0) / stats.count;
            
            // Median
            if (stats.count % 2 == 0) {
                stats.before_median = (before_values[stats.count / 2 - 1] + before_values[stats.count / 2]) / 2.0;
            } else {
                stats.before_median = before_values[stats.count / 2];
            }
            
            // Standard deviation
            double sum_sq_diff = 0.0;
            for (size_t val : before_values) {
                double diff = val - stats.before_avg;
                sum_sq_diff += diff * diff;
            }
            stats.before_stddev = std::sqrt(sum_sq_diff / stats.count);
        }

        // Compute statistics for "after" values
        if (!after_values.empty()) {
            std::sort(after_values.begin(), after_values.end());
            stats.after_min = after_values.front();
            stats.after_max = after_values.back();
            stats.after_avg = std::accumulate(after_values.begin(), after_values.end(), 0.0) / stats.count;
            
            // Median
            if (stats.count % 2 == 0) {
                stats.after_median = (after_values[stats.count / 2 - 1] + after_values[stats.count / 2]) / 2.0;
            } else {
                stats.after_median = after_values[stats.count / 2];
            }
            
            // Standard deviation
            double sum_sq_diff = 0.0;
            for (size_t val : after_values) {
                double diff = val - stats.after_avg;
                sum_sq_diff += diff * diff;
            }
            stats.after_stddev = std::sqrt(sum_sq_diff / stats.count);
        }

        return stats;
    }
};

struct AddPointMetrics {
    size_t candidates_visited = 0;
    size_t candidates_pruned = 0;
    /** For each mutuallyConnectNewElement call: (top_candidates size at entry, selectedNeighbors size). */
    std::vector<std::pair<size_t, size_t>> mutual_connect_sizes;
    /** For each getNeighborsByHeuristic2 call: (good points count, not good points count). */
    std::vector<std::pair<size_t, size_t>> heuristic_good_not_good_counts;

    void reset() {
        candidates_visited = 0;
        candidates_pruned = 0;
        mutual_connect_sizes.clear();
        heuristic_good_not_good_counts.clear();
    }

    void add(const AddPointMetrics& other) {
        candidates_visited += other.candidates_visited;
        candidates_pruned += other.candidates_pruned;
        mutual_connect_sizes.insert(mutual_connect_sizes.end(),
            other.mutual_connect_sizes.begin(),
            other.mutual_connect_sizes.end());
        heuristic_good_not_good_counts.insert(heuristic_good_not_good_counts.end(),
            other.heuristic_good_not_good_counts.begin(),
            other.heuristic_good_not_good_counts.end());
    }

};

// This can be extended to store state for filtering (e.g. from a std::set)
class BaseFilterFunctor {
 public:
    virtual bool operator()(hnswlib::labeltype id) { return true; }
    virtual ~BaseFilterFunctor() {};
};

template<typename dist_t>
class BaseSearchStopCondition {
 public:
    virtual void add_point_to_result(labeltype label, const void *datapoint, dist_t dist) = 0;

    virtual void remove_point_from_result(labeltype label, const void *datapoint, dist_t dist) = 0;

    virtual bool should_stop_search(dist_t candidate_dist, dist_t lowerBound) = 0;

    virtual bool should_consider_candidate(dist_t candidate_dist, dist_t lowerBound) = 0;

    virtual bool should_remove_extra() = 0;

    virtual void filter_results(std::vector<std::pair<dist_t, labeltype >> &candidates) = 0;

    virtual ~BaseSearchStopCondition() {}
};

template <typename T>
class pairGreater {
 public:
    bool operator()(const T& p1, const T& p2) {
        return p1.first > p2.first;
    }
};

template<typename T>
static void writeBinaryPOD(std::ostream &out, const T &podRef) {
    out.write((char *) &podRef, sizeof(T));
}

template<typename T>
static void readBinaryPOD(std::istream &in, T &podRef) {
    in.read((char *) &podRef, sizeof(T));
}

template<typename MTYPE>
using DISTFUNC = MTYPE(*)(const void *, const void *, const void *);

template<typename MTYPE>
class SpaceInterface {
 public:
    // virtual void search(void *);
    virtual size_t get_data_size() = 0;

    virtual DISTFUNC<MTYPE> get_dist_func() = 0;

    virtual void *get_dist_func_param() = 0;

    virtual ~SpaceInterface() {}
};

template<typename dist_t>
class AlgorithmInterface {
 public:
    virtual AddPointMetrics addPoint(const void *datapoint, labeltype label, bool replace_deleted = false, bool enable_pruning = true) = 0;

    virtual std::priority_queue<std::pair<dist_t, labeltype>>
        searchKnn(const void*, size_t, BaseFilterFunctor* isIdAllowed = nullptr) const = 0;

    // Return k nearest neighbor in the order of closer fist
    virtual std::vector<std::pair<dist_t, labeltype>>
        searchKnnCloserFirst(const void* query_data, size_t k, BaseFilterFunctor* isIdAllowed = nullptr) const;

    virtual void saveIndex(const std::string &location) = 0;
    virtual ~AlgorithmInterface(){
    }
};

template<typename dist_t>
std::vector<std::pair<dist_t, labeltype>>
AlgorithmInterface<dist_t>::searchKnnCloserFirst(const void* query_data, size_t k,
                                                 BaseFilterFunctor* isIdAllowed) const {
    std::vector<std::pair<dist_t, labeltype>> result;

    // here searchKnn returns the result in the order of further first
    auto ret = searchKnn(query_data, k, isIdAllowed);
    {
        size_t sz = ret.size();
        result.resize(sz);
        while (!ret.empty()) {
            result[--sz] = ret.top();
            ret.pop();
        }
    }

    return result;
}
}  // namespace hnswlib

#include "space_l2.h"
#include "space_ip.h"
#include "stop_condition.h"
#include "bruteforce.h"
#include "hnswalg.h"
