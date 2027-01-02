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
@end

@implementation NArrayMetalContext
@end

@interface NArrayMetalStorage : NSObject
@property(nonatomic, strong) id<MTLBuffer> buffer;
@property(nonatomic) NSUInteger bytes;
@property(nonatomic) NSUInteger sequence;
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
        if (bytes > context.device.maxBufferLength) {
            set_error("Array exceeds the device's maximum Metal buffer length");
            return nil;
        }
        storage.buffer = [context.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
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
        if (bytes != storage.bytes) {
            set_error("Invalid Metal download size");
            return 0;
        }
        if (!wait_for(metal_context(), storage.sequence)) return 0;
        if (bytes) memcpy(data, storage.buffer.contents, bytes);
        return 1;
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
            [blit fillBuffer:storage.buffer range:NSMakeRange(0, bytes) value:0];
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
        id<MTLCommandBuffer> command = command_buffer(context);
        if (!command) return NULL;

        MPSMatrixMultiplication *multiply = [[MPSMatrixMultiplication alloc] initWithDevice:context.device
            resultRows:rows resultColumns:columns interiorColumns:length];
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
            [multiply encodeToCommandBuffer:command leftMatrix:a rightMatrix:b resultMatrix:c];
        }
        submit(context, command, output);
        return (__bridge_retained void *)output;
    }
}
