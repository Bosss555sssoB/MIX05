#pragma once
#include <mach/mach.h>
#include <sys/resource.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace meterm4 {
struct Reading {
    uint64_t rss, peak_rss, mach_peak_rss, footprint, peak_footprint, compressed;
    int64_t graphics, graphics_compressed, graphics_other;
    int64_t gpu_allocated = -1, gpu_recommended = -1;
    int unified = -1;
    void print(FILE *f=stderr) const {
        std::fprintf(f, "{\"rss\":%llu,\"peak_rss\":%llu,\"mach_peak_rss\":%llu,"
            "\"footprint\":%llu,\"peak_footprint\":%llu,\"compressed\":%llu,"
            "\"graphics\":%lld,\"graphics_compressed\":%lld,\"graphics_other\":%lld,"
            "\"gpu_allocated\":%lld,\"gpu_recommended\":%lld,\"unified\":%d}\n",
            rss,peak_rss,mach_peak_rss,footprint,peak_footprint,compressed,
            graphics,graphics_compressed,graphics_other,gpu_allocated,gpu_recommended,unified);
    }
};
inline Reading sample() {
    task_vm_info_data_t vm{};
    mach_msg_type_number_t count=TASK_VM_INFO_COUNT;
    rusage ru{};
    if (task_info(mach_task_self(),TASK_VM_INFO,reinterpret_cast<task_info_t>(&vm),&count)!=KERN_SUCCESS
        || count<TASK_VM_INFO_REV3_COUNT || getrusage(RUSAGE_SELF,&ru)!=0
        || vm.ledger_phys_footprint_peak<0 || ru.ru_maxrss<0)
        throw std::runtime_error("M4 process memory counters unavailable");
    return {vm.resident_size,uint64_t(ru.ru_maxrss),vm.resident_size_peak,
            vm.phys_footprint,uint64_t(vm.ledger_phys_footprint_peak),vm.compressed,
            vm.ledger_tag_graphics_footprint,vm.ledger_tag_graphics_footprint_compressed,
            vm.ledger_tag_graphics_nofootprint};
}
#ifdef __OBJC__
inline Reading sample(id<MTLDevice> device) {
    if (!device) throw std::runtime_error("No Metal device");
    auto r=sample();
    r.gpu_allocated=device.currentAllocatedSize;
    r.gpu_recommended=device.recommendedMaxWorkingSetSize;
    r.unified=device.hasUnifiedMemory;
    return r;
}
#endif
// One non-overlapping model range. Never fault absent pages back in.
inline size_t present(const void *start,size_t bytes) {
    if (!bytes) return 0;
    const size_t page=getpagesize();
    auto addr=reinterpret_cast<uintptr_t>(start);
    size_t skip=addr%page, total=0;
    addr-=skip;
    char flags[2048];
    while (bytes) {
        size_t used=bytes<sizeof(flags)*page-skip ? bytes : sizeof(flags)*page-skip;
        if (mincore(reinterpret_cast<void*>(addr),used+skip,flags)!=0)
            throw std::runtime_error("mincore failed");
        size_t left=used;
        for (size_t i=0;left;++i) {
            size_t n=left<page-skip ? left : page-skip;
            if (flags[i]&MINCORE_INCORE) total+=n;
            left-=n;
            skip=0;
        }
        bytes-=used;
        addr+=sizeof(flags)*page;
    }
    return total;
}
}
