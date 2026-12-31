// Private bridge. Only the Python wrapper's freshly verified buffers are valid.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace {
thread_local char failure[1024];

void check(bool condition, const char *why, NSError *error = nil) {
    if (!condition)
        throw std::runtime_error(error ? error.localizedDescription.UTF8String : why);
}

struct Runtime {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> direct, raw;

    explicit Runtime(const char *source) {
        device = MTLCreateSystemDefaultDevice();
        check(device && device.hasUnifiedMemory, "Unified-memory Metal device required");
        queue = [device newCommandQueue];
        check(queue != nil, "Unable to create Metal queue");
        MTLCompileOptions *options = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) options.mathMode = MTLMathModeSafe;
        else options.fastMathEnabled = NO;
        NSError *err = nil;
        auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                         options:options error:&err];
        check(lib != nil, "Metal compilation failed", err);
        direct = pipeline(lib, @"direct8");
        raw = pipeline(lib, @"raw4");
    }

    id<MTLComputePipelineState> pipeline(id<MTLLibrary> lib, NSString *name) {
        auto fn = [lib newFunctionWithName:name];
        check(fn != nil, "Missing kernel");
        NSError *err = nil;
        auto p = [device newComputePipelineStateWithFunction:fn error:&err];
        check(p != nil, "Pipeline creation failed", err);
        check(p.threadExecutionWidth == 32 && p.maxTotalThreadsPerThreadgroup >= 128,
              "Requires 32-lane SIMD groups");
        return p;
    }
};

struct Matrix {
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline;
    id<MTLBuffer> data, x, y;
    uint32_t shape[5];

    Matrix(Runtime &rt, const void *bytes, size_t n, uint32_t h, uint32_t d, bool packed)
        : queue(rt.queue), pipeline(packed ? rt.direct : rt.raw), shape{h,d,0,0,0} {
        check(h && d && d % 256 == 0 && d <= 65536 && size_t(h)*d <= (1u<<28),
              "Invalid dimensions");
        check(bytes && n <= rt.device.maxBufferLength, "Invalid weight buffer length");
        if (packed) {
            uint32_t header[8];
            check(n >= sizeof(header), "Short header");
            memcpy(header, bytes, sizeof(header));
            check(!memcmp(bytes,"BF8DIR07",8) && header[2]==h && header[3]==d &&
                  header[4]==7 && n==544+2*d+8*h+size_t(h)*d+4ull*header[5]+8,
                  "Invalid direct8 layout");
        } else check(n == 2ull*h*d, "Invalid raw layout");
        auto opts = MTLResourceStorageModeShared;
        data = [rt.device newBufferWithBytes:bytes length:n options:opts];
        x = [rt.device newBufferWithLength:4*d options:opts];
        y = [rt.device newBufferWithLength:4*h options:opts];
        check(data && x && y, "Metal buffer allocation failed");
    }

    void multiply(const float *input, float *output) {
        memcpy(x.contents, input, x.length);
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        check(enc != nil, "Unable to create encoder");
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:data offset:0 atIndex:0];
        [enc setBuffer:x offset:0 atIndex:1];
        [enc setBuffer:y offset:0 atIndex:2];
        [enc setBytes:shape length:sizeof(shape) atIndex:3];
        // direct8 has no final row guard. Never round the dispatch up.
        NSUInteger rows = shape[0] % 4 == 0 ? 4 : 1;
        [enc dispatchThreadgroups:MTLSizeMake(shape[0]/rows,1,1)
            threadsPerThreadgroup:MTLSizeMake(32*rows,1,1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        check(cb.status == MTLCommandBufferStatusCompleted, "Metal command failed", cb.error);
        memcpy(output, y.contents, y.length);
    }
};

template<class Operation>
int guarded(Operation op) {
    @autoreleasepool {
        @try {
            try { op(); return 0; }
            catch (const std::exception &e) {
                snprintf(failure, sizeof(failure), "%s", e.what());
            }
        } @catch (NSException *ex) {
            snprintf(failure, sizeof(failure), "%s", ex.description.UTF8String);
        }
        return -1;
    }
}
} // namespace

extern "C" const char *matrix_error() { return failure; }

extern "C" int matrix_create(const char *source, const void *bytes, size_t n,
                             uint32_t h, uint32_t d, int packed, void **out) {
    return guarded([&]{
        static Runtime runtime(source);
        *out = new Matrix(runtime, bytes, n, h, d, packed != 0);
    });
}

extern "C" int matrix_mv(void *handle, const float *x, float *y) {
    return guarded([&]{ static_cast<Matrix *>(handle)->multiply(x, y); });
}

extern "C" void matrix_free(void *handle) {
    @autoreleasepool { delete static_cast<Matrix *>(handle); }
}
