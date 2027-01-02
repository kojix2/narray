#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

// All commands share one queue. A failed command invalidates later results on
// this queue, including commands that consume the failed command's output.
@interface NArrayMetalContext : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) NSLock *submission;
@property(nonatomic, strong) NSCondition *completion;
@property(nonatomic, strong) NSMutableIndexSet *finished;
@property(nonatomic) NSUInteger submitted;
@property(nonatomic) NSUInteger completed;
@property(nonatomic) NSUInteger firstFailure;
@property(nonatomic, copy) NSString *failureMessage;
@property(nonatomic, strong) id<MTLLibrary> library;
@property(nonatomic, strong) NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
@end

@implementation NArrayMetalContext
@end

@interface NArrayMetalStorage : NSObject
@property(nonatomic, strong) id<MTLBuffer> buffer;
@property(nonatomic) NSUInteger bytes;
@property(nonatomic) NSUInteger sequence;
@property(nonatomic, copy) NSArray<id<MTLBuffer>> *checks;
@end

@implementation NArrayMetalStorage
@end

static _Thread_local char last_error[768];

static void set_error(const char *message) {
    snprintf(last_error, sizeof(last_error), "%s", message);
}

const char *narray_metal_error(void) {
    return last_error;
}

static NArrayMetalContext *metal_context(void) {
    static NArrayMetalContext *context;
    static dispatch_once_t initialize;
    dispatch_once(&initialize, ^{
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device || !MPSSupportsMTLDevice(device)) return;

        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) return;

        NArrayMetalContext *ready = [NArrayMetalContext new];
        ready.device = device;
        ready.queue = queue;
        ready.submission = [NSLock new];
        ready.completion = [NSCondition new];
        ready.finished = [NSMutableIndexSet new];
        ready.pipelines = [NSMutableDictionary new];
        context = ready;
    });
    if (!context) set_error("Apple Metal and Metal Performance Shaders are unavailable");
    return context;
}

int narray_metal_available(void) {
    @autoreleasepool {
        return metal_context() != nil;
    }
}

static NArrayMetalStorage *allocate(NArrayMetalContext *context, NSUInteger bytes) {
    NArrayMetalStorage *storage = [NArrayMetalStorage new];
    if (bytes) {
        NSUInteger length = (bytes + 3) & ~(NSUInteger)3;
        if (length > context.device.maxBufferLength) {
            set_error("Array exceeds the device's maximum Metal buffer length");
            return nil;
        }
        storage.buffer = [context.device newBufferWithLength:length options:MTLResourceStorageModeShared];
        if (!storage.buffer) {
            set_error("Could not allocate a Metal buffer");
            return nil;
        }
    }
    storage.bytes = bytes;
    return storage;
}

static id<MTLCommandBuffer> command_buffer(NArrayMetalContext *context) {
    id<MTLCommandBuffer> command = [context.queue commandBuffer];
    if (!command) set_error("Could not allocate a Metal command buffer");
    return command;
}

static void submit(NArrayMetalContext *context, id<MTLCommandBuffer> command,
                   NArrayMetalStorage *output) {
    [context.submission lock];
    NSUInteger sequence = ++context.submitted;
    output.sequence = sequence;
    [command addCompletedHandler:^(id<MTLCommandBuffer> completed) {
        [context.completion lock];
        if (completed.status != MTLCommandBufferStatusCompleted &&
            (!context.firstFailure || sequence < context.firstFailure)) {
            context.firstFailure = sequence;
            context.failureMessage = completed.error.localizedDescription ?: @"Metal command failed";
        }
        [context.finished addIndex:sequence];
        while ([context.finished containsIndex:context.completed + 1]) {
            [context.finished removeIndex:++context.completed];
        }
        [context.completion broadcast];
        [context.completion unlock];
    }];
    [command commit];
    [context.submission unlock];
}

static BOOL wait_for(NArrayMetalContext *context, NSUInteger sequence) {
    if (!sequence) return YES;

    [context.completion lock];
    while (context.completed < sequence) [context.completion wait];
    BOOL success = !context.firstFailure || context.firstFailure > sequence;
    if (!success) set_error(context.failureMessage.UTF8String);
    [context.completion unlock];
    return success;
}

static void inherit_status(NArrayMetalStorage *output, NArrayMetalStorage *input) {
    output.sequence = MAX(output.sequence, input.sequence);
    if (input.checks.count == 0 || output.checks == input.checks) return;
    if (!output.checks) {
        output.checks = input.checks;
        return;
    }
    NSMutableOrderedSet<id<MTLBuffer>> *checks = [NSMutableOrderedSet orderedSetWithArray:output.checks];
    [checks addObjectsFromArray:input.checks];
    output.checks = checks.array;
}

static BOOL validate_status(NArrayMetalStorage *storage) {
    // Checked kernels only write these flags. Inspect them after the last
    // producing command has finished, without synchronizing during chaining.
    for (id<MTLBuffer> check in storage.checks) {
        uint32_t status = *(const uint32_t *)check.contents;
        if (status & 1) set_error("Metal index is out of bounds");
        else if (status & 2) set_error("Metal integer division by zero");
        else if (status & 4) set_error("Metal integer conversion or arithmetic overflowed");
        else if (status & 8) set_error("Singular or invalid Metal matrix factorization");
        else if (status & 16) set_error("Metal matrix factorization did not converge");
        else if (status & 32) set_error("Metal integer power requires a nonnegative exponent");
        else if (status & 64) set_error("Invalid Metal covariance weights");
        else if (status != 0) set_error("Metal tensor operation failed");
        if (status) return NO;
    }
    return YES;
}

static const unsigned char compute_source[] = {
#include "metal_source.inc"
    , 0
};

static id<MTLComputePipelineState> pipeline(NArrayMetalContext *context, const char *name) {
    NSString *key = [NSString stringWithUTF8String:name];
    @synchronized (context.pipelines) {
        id<MTLComputePipelineState> cached = context.pipelines[key];
        if (cached) return cached;

        NSError *error = nil;
        if (!context.library) {
            NSString *source = [NSString stringWithUTF8String:(const char *)compute_source];
            MTLCompileOptions *options = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
            if (@available(macOS 15.0, *)) {
                options.mathMode = MTLMathModeSafe;
                options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            } else {
#endif
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                options.fastMathEnabled = NO;
#pragma clang diagnostic pop
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
            }
#endif
            context.library = [context.device newLibraryWithSource:source options:options error:&error];
            if (!context.library) {
                set_error(error.localizedDescription.UTF8String ?: "Could not compile Metal kernels");
                return nil;
            }
        }
        id<MTLFunction> function = [context.library newFunctionWithName:key];
        if (!function) {
            set_error("Metal compute function was not found");
            return nil;
        }
        id<MTLComputePipelineState> result = [context.device newComputePipelineStateWithFunction:function error:&error];
        if (!result) {
            set_error(error.localizedDescription.UTF8String ?: "Could not create a Metal compute pipeline");
            return nil;
        }
        context.pipelines[key] = result;
        return result;
    }
}

void *narray_metal_dispatch(const char *name, void *first, void *second, void *third,
                           size_t bytes, uint32_t count, const uint32_t *parameters,
                           size_t parameter_bytes, uint32_t group_width, uint32_t options) {
    @autoreleasepool {
        NArrayMetalContext *context = metal_context();
        if (!context) return NULL;
        NArrayMetalStorage *output = allocate(context, bytes);
        if (!output) return NULL;
        void *handles[] = {first, second, third};
        for (NSUInteger i = 0; i < 3; i++) inherit_status(output, (__bridge NArrayMetalStorage *)handles[i]);
        BOOL clear = (options & 2) && output.buffer != nil;
        if (!count && !clear) return (__bridge_retained void *)output;

        id<MTLBuffer> status = nil;
        if ((options & 1) && count) {
            status = [context.device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
            if (!status) {
                set_error("Could not allocate a Metal status buffer");
                return NULL;
            }
            *(uint32_t *)status.contents = 0;
            output.checks = output.checks ? [output.checks arrayByAddingObject:status] : @[status];
        }

        id<MTLCommandBuffer> command = command_buffer(context);
        if (!command) return NULL;
        if (clear) {
            id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
            if (!blit) {
                set_error("Could not encode a Metal buffer fill");
                return NULL;
            }
            [blit fillBuffer:output.buffer range:NSMakeRange(0, output.buffer.length) value:0];
            [blit endEncoding];
        }
        if (!count) {
            submit(context, command, output);
            return (__bridge_retained void *)output;
        }

        id<MTLComputePipelineState> state = pipeline(context, name);
        if (!state) return NULL;

        id<MTLBuffer> parameter_buffer = nil;
        if (parameter_bytes > 4096) {
            parameter_buffer = [context.device newBufferWithBytes:parameters length:parameter_bytes
                options:MTLResourceStorageModeShared];
            if (!parameter_buffer) {
                set_error("Could not allocate Metal kernel parameters");
                return NULL;
            }
        }
        if (group_width > state.maxTotalThreadsPerThreadgroup) {
            set_error("Metal kernel requires a larger threadgroup than the device supports");
            return NULL;
        }
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) {
            set_error("Could not encode a Metal compute command");
            return NULL;
        }
        [encoder setComputePipelineState:state];
        for (NSUInteger i = 0; i < 3; i++) {
            NArrayMetalStorage *input = (__bridge NArrayMetalStorage *)handles[i];
            [encoder setBuffer:input.buffer ?: output.buffer offset:0 atIndex:i];
        }
        [encoder setBuffer:output.buffer offset:0 atIndex:3];
        if (status) [encoder setBuffer:status offset:0 atIndex:5];
        if (parameter_buffer) {
            [encoder setBuffer:parameter_buffer offset:0 atIndex:4];
        } else {
            [encoder setBytes:parameters length:parameter_bytes atIndex:4];
        }
        if (group_width) {
            [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(group_width, 1, 1)];
        } else {
            NSUInteger width = MIN(4 * state.threadExecutionWidth, state.maxTotalThreadsPerThreadgroup);
            [encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
        }
        [encoder endEncoding];
        submit(context, command, output);
        return (__bridge_retained void *)output;
    }
}

void *narray_metal_upload(const void *data, size_t bytes) {
    @autoreleasepool {
        NArrayMetalContext *context = metal_context();
        if (!context) return NULL;
        NArrayMetalStorage *storage = allocate(context, bytes);
        if (!storage) return NULL;
        if (bytes) memcpy(storage.buffer.contents, data, bytes);
        return (__bridge_retained void *)storage;
    }
}

int narray_metal_download(void *handle, void *data, size_t bytes) {
    @autoreleasepool {
        NArrayMetalStorage *storage = (__bridge NArrayMetalStorage *)handle;
        if (bytes > storage.bytes) {
            set_error("Invalid Metal download size");
            return 0;
        }
        if (!wait_for(metal_context(), storage.sequence) || !validate_status(storage)) return 0;
        if (bytes) memcpy(data, storage.buffer.contents, bytes);
        return 1;
    }
}

int narray_metal_wait(void *handle) {
    @autoreleasepool {
        NArrayMetalStorage *storage = (__bridge NArrayMetalStorage *)handle;
        return wait_for(metal_context(), storage.sequence) && validate_status(storage);
    }
}

void narray_metal_release(void *handle) {
    @autoreleasepool {
        (void)CFBridgingRelease(handle);
    }
}

void *narray_metal_zeros(size_t bytes) {
    @autoreleasepool {
        NArrayMetalContext *context = metal_context();
        if (!context) return NULL;
        NArrayMetalStorage *storage = allocate(context, bytes);
        if (!storage) return NULL;
        if (bytes) {
            id<MTLCommandBuffer> command = command_buffer(context);
            if (!command) return NULL;
            id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
            if (!blit) {
                set_error("Could not encode a Metal buffer fill");
                return NULL;
            }
            [blit fillBuffer:storage.buffer range:NSMakeRange(0, storage.buffer.length) value:0];
            [blit endEncoding];
            submit(context, command, storage);
        }
        return (__bridge_retained void *)storage;
    }
}

static MPSMatrixDescriptor *matrix_descriptor(NSUInteger rows, NSUInteger columns,
                                              NSUInteger matrices) {
    NSUInteger row_bytes = columns * sizeof(float);
    return [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:columns matrices:matrices
        rowBytes:row_bytes matrixBytes:row_bytes * rows dataType:MPSDataTypeFloat32];
}

void *narray_metal_matmul(void *left_handle, void *right_handle, uint32_t rows,
                         uint32_t length, uint32_t columns, uint32_t batches,
                         const int32_t *left_offsets, const int32_t *right_offsets) {
    @autoreleasepool {
        NArrayMetalStorage *left = (__bridge NArrayMetalStorage *)left_handle;
        NArrayMetalStorage *right = (__bridge NArrayMetalStorage *)right_handle;
        NArrayMetalContext *context = metal_context();
        if (!context) return NULL;
        NArrayMetalStorage *output = allocate(context, (size_t)rows * columns * batches * sizeof(float));
        if (!output) return NULL;
        inherit_status(output, left);
        inherit_status(output, right);
        id<MTLCommandBuffer> command = command_buffer(context);
        if (!command) return NULL;

        MPSMatrixMultiplication *multiply = [[MPSMatrixMultiplication alloc] initWithDevice:context.device
            resultRows:rows resultColumns:columns interiorColumns:length];
        if (!multiply) {
            set_error("Could not initialize MPS matrix multiplication");
            return NULL;
        }
        NSUInteger matrices = left_offsets ? 1 : batches;
        MPSMatrixDescriptor *ad = matrix_descriptor(rows, length, matrices);
        MPSMatrixDescriptor *bd = matrix_descriptor(length, columns, matrices);
        MPSMatrixDescriptor *cd = matrix_descriptor(rows, columns, matrices);
        multiply.batchSize = matrices;

        NSUInteger encodes = left_offsets ? batches : 1;
        for (NSUInteger i = 0; i < encodes; i++) {
            NSUInteger a_offset = left_offsets ? left_offsets[i] * sizeof(float) : 0;
            NSUInteger b_offset = right_offsets ? right_offsets[i] * sizeof(float) : 0;
            NSUInteger c_offset = i * cd.matrixBytes;
            MPSMatrix *a = [[MPSMatrix alloc] initWithBuffer:left.buffer offset:a_offset descriptor:ad];
            MPSMatrix *b = [[MPSMatrix alloc] initWithBuffer:right.buffer offset:b_offset descriptor:bd];
            MPSMatrix *c = [[MPSMatrix alloc] initWithBuffer:output.buffer offset:c_offset descriptor:cd];
            if (!a || !b || !c) {
                set_error("Could not describe an MPS matrix product buffer");
                return NULL;
            }
            [multiply encodeToCommandBuffer:command leftMatrix:a rightMatrix:b resultMatrix:c];
        }
        submit(context, command, output);
        return (__bridge_retained void *)output;
    }
}

void *narray_metal_lu(void *handle, uint32_t order) {
    @autoreleasepool {
        NArrayMetalStorage *input = (__bridge NArrayMetalStorage *)handle;
        NArrayMetalContext *context = metal_context();
        if (!context) return NULL;
        size_t factor_bytes = (size_t)order * order * sizeof(float);
        size_t pivot_bytes = (size_t)order * sizeof(uint32_t);
        NArrayMetalStorage *output = allocate(context, factor_bytes + pivot_bytes + sizeof(int32_t));
        if (!output) return NULL;
        inherit_status(output, input);

        id<MTLBuffer> status = [context.device newBufferWithLength:sizeof(int32_t) options:MTLResourceStorageModePrivate];
        if (!status) {
            set_error("Could not allocate MPS decomposition status");
            return NULL;
        }
        MPSMatrixDescriptor *md = matrix_descriptor(order, order, 1);
        MPSMatrixDescriptor *pd = [MPSMatrixDescriptor matrixDescriptorWithRows:1 columns:order
            rowBytes:pivot_bytes dataType:MPSDataTypeUInt32];
        MPSMatrix *source = [[MPSMatrix alloc] initWithBuffer:input.buffer descriptor:md];
        MPSMatrix *factors = [[MPSMatrix alloc] initWithBuffer:output.buffer descriptor:md];
        MPSMatrix *pivots = [[MPSMatrix alloc] initWithBuffer:output.buffer offset:factor_bytes descriptor:pd];
        MPSMatrixDecompositionLU *lu = [[MPSMatrixDecompositionLU alloc] initWithDevice:context.device
            rows:order columns:order];
        if (!source || !factors || !pivots || !lu) {
            set_error("Could not initialize MPS LU decomposition");
            return NULL;
        }
        id<MTLCommandBuffer> command = command_buffer(context);
        if (!command) return NULL;
        [lu encodeToCommandBuffer:command sourceMatrix:source resultMatrix:factors pivotIndices:pivots status:status];
        id<MTLBlitCommandEncoder> copy = [command blitCommandEncoder];
        if (!copy) {
            set_error("Could not encode an MPS decomposition status copy");
            return NULL;
        }
        [copy copyFromBuffer:status sourceOffset:0 toBuffer:output.buffer
            destinationOffset:factor_bytes + pivot_bytes size:sizeof(int32_t)];
        [copy endEncoding];
        submit(context, command, output);
        return (__bridge_retained void *)output;
    }
}
