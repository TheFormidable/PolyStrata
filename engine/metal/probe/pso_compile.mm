// Compile one kernel of one MSL file and time it, to isolate a pipeline that hangs the Metal compiler.
// The file comes from STRATA_METAL_MSL_DUMP=<dir>. Build and run by hand:
//   clang++ -fobjc-arc metal/probe/pso_compile.mm -framework Metal -framework Foundation -o pso_compile
//   ./pso_compile <file.metal> <kernel> [fast|safe]
#import <Metal/Metal.h>
#include <chrono>
#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "use: %s file.metal kernel [fast|safe]\n", argv[0]); return 2; }
    @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&err];
        if (!src) { std::fprintf(stderr, "cannot read %s\n", argv[1]); return 2; }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        MTLCompileOptions* o = [MTLCompileOptions new];
        if (@available(macOS 15.0, *))
            o.mathMode = argc > 3 && !std::strcmp(argv[3], "safe") ? MTLMathModeSafe : MTLMathModeFast;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:o error:&err];
        std::printf("library %s %.1f s\n", lib ? "ok" : err.localizedDescription.UTF8String, secs());
        std::fflush(stdout);
        id<MTLFunction> fn = [lib newFunctionWithName:@(argv[2])];
        if (!fn) { std::fprintf(stderr, "no function %s\n", argv[2]); return 1; }
        id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
        std::printf("pipeline %s %.1f s\n", ps ? "ok" : err.localizedDescription.UTF8String, secs());
        return ps ? 0 : 1;
    }
}
