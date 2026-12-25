// The host buffers of a device are staging memory for weights that are read with O_DIRECT (see llama-moe-cache.cpp).
// Checks that such a read works, and that the device then gets the right bytes.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

#if defined(__linux__)

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

static constexpr size_t ALIGN = 4096;
static constexpr size_t SIZE  = 4*1024*1024;

// in the current directory: /tmp may be a tmpfs, where O_DIRECT is not direct
static int open_test_file(const std::vector<uint8_t> & data) {
    char path[] = "test-host-buffer-direct-io-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) {
        return -1;
    }
    const bool ok = write(fd, data.data(), data.size()) == (ssize_t) data.size() && fsync(fd) == 0;
    close(fd);
    const int direct_fd = ok ? open(path, O_RDONLY | O_DIRECT) : -1;
    unlink(path);
    return direct_fd;
}

static bool test_device(ggml_backend_dev_t dev, int fd, const std::vector<uint8_t> & data) {
    ggml_backend_buffer_ptr host(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(dev), SIZE));
    GGML_ASSERT(host);
    void * base = ggml_backend_buffer_get_base(host.get());

    if ((uintptr_t) base % ALIGN != 0) {
        printf("  FAIL: the host buffer is not aligned to %zu bytes\n", ALIGN);
        return false;
    }
    const ssize_t n = pread(fd, base, SIZE, 0);
    if (n != (ssize_t) SIZE) {
        printf("  FAIL: O_DIRECT read into the host buffer: %s\n", n < 0 ? strerror(errno) : "short read");
        return false;
    }
    if (memcmp(base, data.data(), SIZE) != 0) {
        printf("  FAIL: the host buffer does not have the data of the file\n");
        return false;
    }

    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead(), nullptr, /*.no_alloc =*/ true }));
    ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, SIZE);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    GGML_ASSERT(buf);

    ggml_backend_tensor_set_async(backend.get(), t, base, 0, SIZE);
    ggml_backend_synchronize(backend.get());

    std::vector<uint8_t> out(SIZE);
    ggml_backend_tensor_get(t, out.data(), 0, SIZE);
    if (out != data) {
        printf("  FAIL: the device does not have the data of the host buffer\n");
        return false;
    }
    printf("  OK\n");
    return true;
}

int main() {
    ggml_backend_load_all();

    std::vector<uint8_t> data(SIZE);
    for (size_t i = 0; i < SIZE; ++i) {
        data[i] = (uint8_t) ((i*2654435761u) >> 24);
    }

    const int fd = open_test_file(data);
    std::unique_ptr<void, decltype(&free)> plain(aligned_alloc(ALIGN, SIZE), free);
    if (fd < 0 || pread(fd, plain.get(), SIZE, 0) != (ssize_t) SIZE) {
        printf("SKIP: no O_DIRECT reads in the current directory\n");
        return 0;
    }

    int n_fail = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU || !ggml_backend_dev_host_buffer_type(dev)) {
            continue;
        }
        printf("%s (%s)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
        n_fail += !test_device(dev, fd, data);
    }
    close(fd);

    return n_fail == 0 ? 0 : 1;
}

#else

int main() {
    printf("SKIP: O_DIRECT is only used on Linux\n");
    return 0;
}

#endif
