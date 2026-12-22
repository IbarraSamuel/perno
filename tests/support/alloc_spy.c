#if !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#elif defined(__linux__)
#include <link.h>
#include <sys/syscall.h>
#endif

#define ALLOC_SPY_RING_CAP 16
#define ALLOC_SPY_MAX_OSSL_RANGES 16

typedef struct {
    _Atomic uint64_t seq;
    uint64_t tid;
    const char *op;
    size_t size;
    int is_ossl_wpacket;
} alloc_spy_event_t;

typedef struct {
    _Atomic uintptr_t lo;
    _Atomic uintptr_t hi;
} spy_addr_range_t;

typedef struct {
    uintptr_t lo;
    uintptr_t hi;
} spy_raw_range_t;

static _Atomic uint64_t g_alloc_count = 0;
static _Atomic uint64_t g_alloc_40_count = 0;
static _Atomic uint64_t g_free_count = 0;
static _Atomic int64_t g_live_count = 0;
static _Atomic int64_t g_live_baseline = 0;
static _Atomic int g_enabled = 1;
static alloc_spy_event_t g_ring[ALLOC_SPY_RING_CAP];
static _Atomic uint64_t g_ring_write_seq = 0;
static spy_addr_range_t g_ossl_ranges[ALLOC_SPY_MAX_OSSL_RANGES];
static _Atomic uint32_t g_ossl_range_count = 0;
static __thread uint64_t t_alloc_count = 0;
static __thread uint64_t t_free_count = 0;
static __thread int t_in_hook = 0;

static int spy_is_openssl_lib_name(const char *path) {
    if (path == NULL || path[0] == '\0') {
        return 0;
    }
    const char *base = strrchr(path, '/');
    base = base ? (base + 1) : path;
    return (strncmp(base, "libcrypto", 9) == 0 ||
            strncmp(base, "libssl", 6) == 0);
}

#if defined(__APPLE__)
static void spy_refresh_openssl_ranges(void) {
    spy_raw_range_t found[ALLOC_SPY_MAX_OSSL_RANGES];
    uint32_t count = 0;
    uint32_t img_count = _dyld_image_count();
    for (uint32_t i = 0; i < img_count && count < ALLOC_SPY_MAX_OSSL_RANGES; i++) {
        const char *name = _dyld_get_image_name(i);
        if (!spy_is_openssl_lib_name(name)) {
            continue;
        }
        const struct mach_header *hdr = _dyld_get_image_header(i);
        if (hdr == NULL || hdr->magic != MH_MAGIC_64) {
            continue;
        }
        struct mach_header_64 hdr64;
        memcpy(&hdr64, hdr, sizeof(hdr64));
        uintptr_t slide = (uintptr_t)_dyld_get_image_vmaddr_slide(i);
        const uint8_t *cmd_ptr = ((const uint8_t *)hdr) + sizeof(struct mach_header_64);
        for (uint32_t c = 0; c < hdr64.ncmds && count < ALLOC_SPY_MAX_OSSL_RANGES; c++) {
            struct load_command lc;
            memcpy(&lc, cmd_ptr, sizeof(lc));
            if (lc.cmd == LC_SEGMENT_64 && lc.cmdsize >= sizeof(struct segment_command_64)) {
                struct segment_command_64 seg;
                memcpy(&seg, cmd_ptr, sizeof(seg));
                if (strncmp(seg.segname, "__TEXT", 6) == 0 && seg.vmsize > 0) {
                    uintptr_t lo = (uintptr_t)seg.vmaddr + slide;
                    uintptr_t hi = lo + (uintptr_t)seg.vmsize;
                    if (hi > lo) {
                        found[count].lo = lo;
                        found[count].hi = hi;
                        count++;
                    }
                }
            }
            if (lc.cmdsize == 0) {
                break;
            }
            cmd_ptr += lc.cmdsize;
        }
    }
    atomic_store_explicit(&g_ossl_range_count, 0, memory_order_release);
    for (uint32_t i = 0; i < count; i++) {
        atomic_store_explicit(&g_ossl_ranges[i].lo, found[i].lo, memory_order_relaxed);
        atomic_store_explicit(&g_ossl_ranges[i].hi, found[i].hi, memory_order_relaxed);
    }
    atomic_store_explicit(&g_ossl_range_count, count, memory_order_release);
}
#elif defined(__linux__)
typedef struct {
    spy_raw_range_t ranges[ALLOC_SPY_MAX_OSSL_RANGES];
    uint32_t count;
} spy_phdr_ctx_t;

static int spy_phdr_cb(struct dl_phdr_info *info, size_t size, void *data) {
    (void)size;
    spy_phdr_ctx_t *ctx = (spy_phdr_ctx_t *)data;
    if (!spy_is_openssl_lib_name(info->dlpi_name)) {
        return 0;
    }
    for (ElfW(Half) i = 0;
         i < info->dlpi_phnum && ctx->count < ALLOC_SPY_MAX_OSSL_RANGES;
         i++) {
        const ElfW(Phdr) *ph = &info->dlpi_phdr[i];
        if (ph->p_type == PT_LOAD && (ph->p_flags & PF_X) != 0 && ph->p_memsz > 0) {
            uintptr_t lo = (uintptr_t)info->dlpi_addr + (uintptr_t)ph->p_vaddr;
            uintptr_t hi = lo + (uintptr_t)ph->p_memsz;
            if (hi > lo) {
                ctx->ranges[ctx->count].lo = lo;
                ctx->ranges[ctx->count].hi = hi;
                ctx->count++;
            }
        }
    }
    return 0;
}

static void spy_refresh_openssl_ranges(void) {
    spy_phdr_ctx_t ctx;
    ctx.count = 0;
    dl_iterate_phdr(spy_phdr_cb, &ctx);
    atomic_store_explicit(&g_ossl_range_count, 0, memory_order_release);
    for (uint32_t i = 0; i < ctx.count; i++) {
        atomic_store_explicit(&g_ossl_ranges[i].lo, ctx.ranges[i].lo, memory_order_relaxed);
        atomic_store_explicit(&g_ossl_ranges[i].hi, ctx.ranges[i].hi, memory_order_relaxed);
    }
    atomic_store_explicit(&g_ossl_range_count, ctx.count, memory_order_release);
}
#else
static void spy_refresh_openssl_ranges(void) {
    atomic_store_explicit(&g_ossl_range_count, 0, memory_order_release);
}
#endif

static inline int spy_caller_in_openssl(const void *caller_pc) {
    if (caller_pc == NULL) {
        return 0;
    }
    uintptr_t pc = (uintptr_t)caller_pc;
    uint32_t n = atomic_load_explicit(&g_ossl_range_count, memory_order_acquire);
    for (uint32_t i = 0; i < n; i++) {
        uintptr_t lo = atomic_load_explicit(&g_ossl_ranges[i].lo, memory_order_relaxed);
        uintptr_t hi = atomic_load_explicit(&g_ossl_ranges[i].hi, memory_order_relaxed);
        if (pc >= lo && pc < hi) {
            return 1;
        }
    }
    return 0;
}

static inline uint64_t spy_current_tid(void) {
#if defined(__APPLE__)
    uint64_t tid = 0;
    pthread_threadid_np(NULL, &tid);
    return tid;
#elif defined(__linux__)
    return (uint64_t)syscall(SYS_gettid);
#else
    return (uint64_t)(uintptr_t)pthread_self();
#endif
}

__attribute__((visibility("default")))
void perno_alloc_spy_reset(void) {
    int prev = t_in_hook;
    t_in_hook = 1;
    spy_refresh_openssl_ranges();
    t_in_hook = prev;
    atomic_store_explicit(&g_alloc_count, 0, memory_order_seq_cst);
    atomic_store_explicit(&g_alloc_40_count, 0, memory_order_seq_cst);
    atomic_store_explicit(&g_free_count, 0, memory_order_seq_cst);
    int64_t live_now = atomic_load_explicit(&g_live_count, memory_order_seq_cst);
    atomic_store_explicit(&g_live_baseline, live_now, memory_order_seq_cst);
    atomic_store_explicit(&g_ring_write_seq, 0, memory_order_seq_cst);
    for (int i = 0; i < ALLOC_SPY_RING_CAP; i++) {
        atomic_store_explicit(&g_ring[i].seq, 0, memory_order_relaxed);
    }
}

__attribute__((visibility("default")))
uint64_t perno_alloc_spy_count(void) {
    return atomic_load_explicit(&g_alloc_count, memory_order_seq_cst);
}

__attribute__((visibility("default")))
uint64_t perno_alloc_spy_non_ossl_wpacket_count(void) {
    uint64_t total = atomic_load_explicit(&g_alloc_count, memory_order_seq_cst);
    uint64_t w40 = atomic_load_explicit(&g_alloc_40_count, memory_order_seq_cst);
    return total >= w40 ? (total - w40) : 0;
}

__attribute__((visibility("default")))
uint64_t perno_alloc_spy_free_count(void) {
    return atomic_load_explicit(&g_free_count, memory_order_seq_cst);
}

__attribute__((visibility("default")))
int64_t perno_alloc_spy_live_count(void) {
    return atomic_load_explicit(&g_live_count, memory_order_seq_cst);
}

__attribute__((visibility("default")))
int64_t perno_alloc_spy_live_delta(void) {
    int64_t live_now = atomic_load_explicit(&g_live_count, memory_order_seq_cst);
    int64_t baseline = atomic_load_explicit(&g_live_baseline, memory_order_seq_cst);
    return live_now - baseline;
}

__attribute__((visibility("default")))
uint64_t perno_alloc_spy_recent_count(void) {
    uint64_t written = atomic_load_explicit(&g_ring_write_seq, memory_order_acquire);
    return written < (uint64_t)ALLOC_SPY_RING_CAP ? written : (uint64_t)ALLOC_SPY_RING_CAP;
}

__attribute__((visibility("default")))
void perno_alloc_spy_dump_recent(void) {
    char buf[224];
    uint64_t total = atomic_load_explicit(&g_ring_write_seq, memory_order_acquire);
    int64_t live_now = atomic_load_explicit(&g_live_count, memory_order_seq_cst);
    int64_t delta = perno_alloc_spy_live_delta();
    int n = snprintf(
        buf,
        sizeof(buf),
        "[alloc_spy] recent allocations (total_recorded=%llu, live=%lld, live_delta=%lld, showing up to %d):\n",
        (unsigned long long)total,
        (long long)live_now,
        (long long)delta,
        ALLOC_SPY_RING_CAP
    );
    if (n > 0) {
        size_t len = (size_t)n < sizeof(buf) ? (size_t)n : sizeof(buf) - 1;
        ssize_t ignored = write(STDERR_FILENO, buf, len);
        (void)ignored;
    }
    uint64_t start = total > (uint64_t)ALLOC_SPY_RING_CAP
        ? total - (uint64_t)ALLOC_SPY_RING_CAP
        : 0;
    for (uint64_t idx = start; idx < total; idx++) {
        const alloc_spy_event_t *slot = &g_ring[idx & (ALLOC_SPY_RING_CAP - 1)];
        uint64_t seq = atomic_load_explicit(&slot->seq, memory_order_acquire);
        if (seq == idx + 1) {
            const char *op = slot->op ? slot->op : "unknown";
            int m = snprintf(
                buf,
                sizeof(buf),
                "  #%llu tid=%llu op=%s size=%zu ossl_wpacket=%d\n",
                (unsigned long long)seq,
                (unsigned long long)slot->tid,
                op,
                slot->size,
                slot->is_ossl_wpacket
            );
            if (m > 0) {
                size_t len = (size_t)m < sizeof(buf) ? (size_t)m : sizeof(buf) - 1;
                ssize_t ignored = write(STDERR_FILENO, buf, len);
                (void)ignored;
            }
        }
    }
}

__attribute__((visibility("default")))
void perno_alloc_spy_thread_reset(void) {
    t_alloc_count = 0;
    t_free_count = 0;
}

__attribute__((visibility("default")))
uint64_t perno_alloc_spy_thread_count(void) {
    return t_alloc_count;
}

__attribute__((visibility("default")))
uint64_t perno_alloc_spy_thread_free_count(void) {
    return t_free_count;
}

__attribute__((visibility("default")))
void perno_alloc_spy_set_enabled(int enabled) {
    atomic_store_explicit(&g_enabled, enabled ? 1 : 0, memory_order_seq_cst);
}

static inline void spy_record_alloc(
    const char *op, size_t size, const void *caller_pc
) {
    if (atomic_load_explicit(&g_enabled, memory_order_relaxed) != 0) {
        atomic_fetch_add_explicit(&g_alloc_count, 1, memory_order_relaxed);
        int is_ossl_wp = 0;
        if (size == 40 && op != NULL && op[0] == 'm' &&
            spy_caller_in_openssl(caller_pc)) {
            is_ossl_wp = 1;
            atomic_fetch_add_explicit(&g_alloc_40_count, 1, memory_order_relaxed);
        }
        t_alloc_count += 1;
        uint64_t idx = atomic_fetch_add_explicit(
            &g_ring_write_seq, 1, memory_order_relaxed
        );
        alloc_spy_event_t *slot = &g_ring[idx & (ALLOC_SPY_RING_CAP - 1)];
        slot->tid = spy_current_tid();
        slot->op = op;
        slot->size = size;
        slot->is_ossl_wpacket = is_ossl_wp;
        atomic_store_explicit(&slot->seq, idx + 1, memory_order_release);
    }
}

static inline void spy_live_inc(void) {
    atomic_fetch_add_explicit(&g_live_count, 1, memory_order_relaxed);
}

static inline void spy_live_dec(void) {
    atomic_fetch_sub_explicit(&g_live_count, 1, memory_order_relaxed);
}

static inline void spy_record_free(void) {
    spy_live_dec();
    if (atomic_load_explicit(&g_enabled, memory_order_relaxed) != 0) {
        atomic_fetch_add_explicit(&g_free_count, 1, memory_order_relaxed);
        t_free_count += 1;
    }
}

#if defined(__APPLE__)

/*
 * KGEN_CompilerRT_AlignedAlloc / KGEN_CompilerRT_AlignedFree live in
 * libKGENCompilerRTShared.dylib in Mojo-built binaries; compiled with
 * `-undefined dynamic_lookup` so the interposer links cleanly as a standalone
 * shared library and dyld binds it at process startup when
 * DYLD_INSERT_LIBRARIES is active.
 */
extern void *KGEN_CompilerRT_AlignedAlloc(ssize_t alignment, ssize_t size);
extern void KGEN_CompilerRT_AlignedFree(void *ptr);

#define DYLD_INTERPOSE(_replacement, _replacee)                                \
    __attribute__((used)) static struct {                                      \
        const void *replacement;                                               \
        const void *replacee;                                                  \
    } _interpose_##_replacee __attribute__((section("__DATA,__interpose"))) = { \
        (const void *)(unsigned long)&_replacement,                            \
        (const void *)(unsigned long)&_replacee                                \
    };

static void *spy_malloc(size_t size) {
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc("malloc", size, __builtin_return_address(0));
        void *res = malloc(size);
        if (res != NULL) {
            spy_live_inc();
        }
        t_in_hook = 0;
        return res;
    }
    return malloc(size);
}

static void *spy_calloc(size_t nmemb, size_t size) {
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc("calloc", nmemb * size, NULL);
        void *res = calloc(nmemb, size);
        if (res != NULL) {
            spy_live_inc();
        }
        t_in_hook = 0;
        return res;
    }
    return calloc(nmemb, size);
}

static void *spy_realloc(void *ptr, size_t size) {
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc("realloc", size, NULL);
        void *res = realloc(ptr, size);
        if (ptr == NULL) {
            if (res != NULL) {
                spy_live_inc();
            }
        } else if (size == 0 && res == NULL) {
            spy_live_dec();
        }
        t_in_hook = 0;
        return res;
    }
    return realloc(ptr, size);
}

static void *spy_reallocf(void *ptr, size_t size) {
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc("reallocf", size, NULL);
        void *res = reallocf(ptr, size);
        if (ptr == NULL) {
            if (res != NULL) {
                spy_live_inc();
            }
        } else if (res == NULL) {
            spy_live_dec();
        }
        t_in_hook = 0;
        return res;
    }
    return reallocf(ptr, size);
}

static void spy_free(void *ptr) {
    if (t_in_hook == 0) {
        t_in_hook = 1;
        if (ptr != NULL) {
            spy_record_free();
        }
        free(ptr);
        t_in_hook = 0;
        return;
    }
    free(ptr);
}

static int spy_posix_memalign(void **memptr, size_t alignment, size_t size) {
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc("posix_memalign", size, NULL);
        int res = posix_memalign(memptr, alignment, size);
        if (res == 0 && (uintptr_t)memptr != 0 && *memptr != NULL) {
            spy_live_inc();
        }
        t_in_hook = 0;
        return res;
    }
    return posix_memalign(memptr, alignment, size);
}

static void *spy_aligned_alloc(size_t alignment, size_t size) {
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc("aligned_alloc", size, NULL);
        void *res = aligned_alloc(alignment, size);
        if (res != NULL) {
            spy_live_inc();
        }
        t_in_hook = 0;
        return res;
    }
    return aligned_alloc(alignment, size);
}

static void *spy_KGEN_CompilerRT_AlignedAlloc(ssize_t alignment, ssize_t size) {
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc("KGEN_CompilerRT_AlignedAlloc", size > 0 ? (size_t)size : 0, NULL);
        void *res = KGEN_CompilerRT_AlignedAlloc(alignment, size);
        if (res != NULL) {
            spy_live_inc();
        }
        t_in_hook = 0;
        return res;
    }
    return KGEN_CompilerRT_AlignedAlloc(alignment, size);
}

static void spy_KGEN_CompilerRT_AlignedFree(void *ptr) {
    if (t_in_hook == 0) {
        t_in_hook = 1;
        if (ptr != NULL) {
            spy_record_free();
        }
        KGEN_CompilerRT_AlignedFree(ptr);
        t_in_hook = 0;
        return;
    }
    KGEN_CompilerRT_AlignedFree(ptr);
}

DYLD_INTERPOSE(spy_malloc, malloc)
DYLD_INTERPOSE(spy_calloc, calloc)
DYLD_INTERPOSE(spy_realloc, realloc)
DYLD_INTERPOSE(spy_reallocf, reallocf)
DYLD_INTERPOSE(spy_free, free)
DYLD_INTERPOSE(spy_posix_memalign, posix_memalign)
DYLD_INTERPOSE(spy_aligned_alloc, aligned_alloc)
DYLD_INTERPOSE(spy_KGEN_CompilerRT_AlignedAlloc, KGEN_CompilerRT_AlignedAlloc)
DYLD_INTERPOSE(spy_KGEN_CompilerRT_AlignedFree, KGEN_CompilerRT_AlignedFree)

__attribute__((constructor))
static void perno_alloc_spy_darwin_ctor(void) {
    /*
     * Prevent arm64 libperno_tls_alloc_spy.dylib from propagating into child
     * subprocesses (e.g., Apple-signed arm64e /bin/sh or openssl CLI).
     * The interposer is already bound in this process by dyld.
     */
    unsetenv("DYLD_INSERT_LIBRARIES");
}

#else /* Linux / ELF LD_PRELOAD */

typedef void *(*malloc_fn_t)(size_t);
typedef void *(*calloc_fn_t)(size_t, size_t);
typedef void *(*realloc_fn_t)(void *, size_t);
typedef void *(*reallocarray_fn_t)(void *, size_t, size_t);
typedef void (*free_fn_t)(void *);
typedef int (*posix_memalign_fn_t)(void **, size_t, size_t);
typedef void *(*aligned_alloc_fn_t)(size_t, size_t);
typedef void *(*kgen_aligned_alloc_fn_t)(ssize_t, ssize_t);
typedef void (*kgen_aligned_free_fn_t)(void *);

static _Atomic uintptr_t real_malloc_ptr = 0;
static _Atomic uintptr_t real_calloc_ptr = 0;
static _Atomic uintptr_t real_realloc_ptr = 0;
static _Atomic uintptr_t real_reallocarray_ptr = 0;
static _Atomic uintptr_t real_free_ptr = 0;
static _Atomic uintptr_t real_posix_memalign_ptr = 0;
static _Atomic uintptr_t real_aligned_alloc_ptr = 0;
static _Atomic uintptr_t real_kgen_aligned_alloc_ptr = 0;
static _Atomic uintptr_t real_kgen_aligned_free_ptr = 0;

static _Alignas(16) unsigned char g_bootstrap_buf[65536];
static _Atomic size_t g_bootstrap_off = 0;
static __thread int t_resolving = 0;

static inline uintptr_t load_sym(const _Atomic uintptr_t *slot) {
    return atomic_load_explicit(slot, memory_order_acquire);
}

static inline void store_sym(_Atomic uintptr_t *slot, void *fn) {
    if (fn != NULL) {
        atomic_store_explicit(slot, (uintptr_t)fn, memory_order_release);
    }
}

static inline int is_bootstrap_ptr(const void *ptr) {
    uintptr_t p = (uintptr_t)ptr;
    uintptr_t lo = (uintptr_t)g_bootstrap_buf;
    uintptr_t hi = lo + sizeof(g_bootstrap_buf);
    return p >= lo && p < hi;
}

static inline size_t bootstrap_ptr_size(const void *ptr) {
    uintptr_t p = (uintptr_t)ptr;
    uintptr_t lo = (uintptr_t)g_bootstrap_buf;
    if (p < lo + 16) {
        return 0;
    }
    const size_t *hdr = (const size_t *)(p - 16);
    return hdr[0];
}

static void *bootstrap_alloc_aligned(size_t alignment, size_t size) {
    if (alignment < 16) {
        alignment = 16;
    }
    if ((alignment & (alignment - 1)) != 0) {
        size_t p2 = 16;
        while (p2 < alignment && p2 <= (sizeof(g_bootstrap_buf) >> 1)) {
            p2 <<= 1;
        }
        alignment = p2;
    }
    uintptr_t base = (uintptr_t)g_bootstrap_buf;
    size_t cur = atomic_load_explicit(&g_bootstrap_off, memory_order_relaxed);
    for (;;) {
        uintptr_t raw_start = base + cur + 16;
        uintptr_t aligned = (raw_start + (alignment - 1)) & ~(uintptr_t)(alignment - 1);
        size_t start_off = (size_t)(aligned - base);
        if (size > sizeof(g_bootstrap_buf) || start_off > sizeof(g_bootstrap_buf) - size) {
            return NULL;
        }
        size_t next_off = start_off + size;
        if (atomic_compare_exchange_weak_explicit(
                &g_bootstrap_off, &cur, next_off,
                memory_order_acq_rel, memory_order_relaxed)) {
            size_t *hdr = (size_t *)(aligned - 16);
            hdr[0] = size;
            hdr[1] = 0;
            return (void *)aligned;
        }
    }
}

static void *bootstrap_alloc(size_t size) {
    return bootstrap_alloc_aligned(16, size);
}

static void resolve_symbols(void) {
    if (t_resolving) {
        return;
    }
    t_resolving = 1;
    if (load_sym(&real_malloc_ptr) == 0) {
        store_sym(&real_malloc_ptr, dlsym(RTLD_NEXT, "malloc"));
    }
    if (load_sym(&real_calloc_ptr) == 0) {
        store_sym(&real_calloc_ptr, dlsym(RTLD_NEXT, "calloc"));
    }
    if (load_sym(&real_realloc_ptr) == 0) {
        store_sym(&real_realloc_ptr, dlsym(RTLD_NEXT, "realloc"));
    }
    if (load_sym(&real_reallocarray_ptr) == 0) {
        store_sym(&real_reallocarray_ptr, dlsym(RTLD_NEXT, "reallocarray"));
    }
    if (load_sym(&real_free_ptr) == 0) {
        store_sym(&real_free_ptr, dlsym(RTLD_NEXT, "free"));
    }
    if (load_sym(&real_posix_memalign_ptr) == 0) {
        store_sym(&real_posix_memalign_ptr, dlsym(RTLD_NEXT, "posix_memalign"));
    }
    if (load_sym(&real_aligned_alloc_ptr) == 0) {
        store_sym(&real_aligned_alloc_ptr, dlsym(RTLD_NEXT, "aligned_alloc"));
    }
    if (load_sym(&real_kgen_aligned_alloc_ptr) == 0) {
        store_sym(&real_kgen_aligned_alloc_ptr, dlsym(RTLD_NEXT, "KGEN_CompilerRT_AlignedAlloc"));
    }
    if (load_sym(&real_kgen_aligned_free_ptr) == 0) {
        store_sym(&real_kgen_aligned_free_ptr, dlsym(RTLD_NEXT, "KGEN_CompilerRT_AlignedFree"));
    }
    t_resolving = 0;
}

__attribute__((constructor))
static void perno_alloc_spy_ctor(void) {
    resolve_symbols();
}

static size_t normalize_posix_alignment(ssize_t alignment) {
    size_t align = alignment > (ssize_t)sizeof(void *) ? (size_t)alignment : sizeof(void *);
    if ((align & (align - 1)) != 0) {
        size_t p2 = sizeof(void *);
        while (p2 < align && p2 < (SIZE_MAX >> 1)) {
            p2 <<= 1;
        }
        align = p2;
    }
    return align;
}

static void *call_real_kgen_aligned_alloc(ssize_t alignment, ssize_t size) {
    if (size < 0) {
        return NULL;
    }
    kgen_aligned_alloc_fn_t kgen_fn =
        (kgen_aligned_alloc_fn_t)load_sym(&real_kgen_aligned_alloc_ptr);
    if (kgen_fn != NULL) {
        return kgen_fn(alignment, size);
    }
    posix_memalign_fn_t pma_fn =
        (posix_memalign_fn_t)load_sym(&real_posix_memalign_ptr);
    if (pma_fn != NULL) {
        void *res = NULL;
        size_t align = normalize_posix_alignment(alignment);
        if (pma_fn(&res, align, (size_t)size) != 0) {
            return NULL;
        }
        return res;
    }
    if (t_resolving) {
        return bootstrap_alloc_aligned(normalize_posix_alignment(alignment), (size_t)size);
    }
    return NULL;
}

static void call_real_kgen_aligned_free(void *ptr) {
    if (!ptr || is_bootstrap_ptr(ptr)) {
        return;
    }
    kgen_aligned_free_fn_t kgen_fn =
        (kgen_aligned_free_fn_t)load_sym(&real_kgen_aligned_free_ptr);
    if (kgen_fn != NULL) {
        kgen_fn(ptr);
        return;
    }
    free_fn_t free_fn = (free_fn_t)load_sym(&real_free_ptr);
    if (free_fn != NULL) {
        free_fn(ptr);
    }
}

__attribute__((visibility("default")))
void *malloc(size_t size) {
    malloc_fn_t fn = (malloc_fn_t)load_sym(&real_malloc_ptr);
    if (!fn) {
        if (t_resolving) {
            return bootstrap_alloc(size);
        }
        resolve_symbols();
        fn = (malloc_fn_t)load_sym(&real_malloc_ptr);
        if (!fn) {
            return bootstrap_alloc(size);
        }
    }
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc("malloc", size, __builtin_return_address(0));
        void *res = fn(size);
        if (res != NULL) {
            spy_live_inc();
        }
        t_in_hook = 0;
        return res;
    }
    return fn(size);
}

__attribute__((visibility("default")))
void *calloc(size_t nmemb, size_t size) {
    if (nmemb != 0 && size > SIZE_MAX / nmemb) {
        errno = ENOMEM;
        return NULL;
    }
    calloc_fn_t fn = (calloc_fn_t)load_sym(&real_calloc_ptr);
    if (!fn) {
        size_t total = nmemb * size;
        if (t_resolving) {
            void *p = bootstrap_alloc(total);
            if (p) {
                memset(p, 0, total);
            }
            return p;
        }
        resolve_symbols();
        fn = (calloc_fn_t)load_sym(&real_calloc_ptr);
        if (!fn) {
            void *p = bootstrap_alloc(total);
            if (p) {
                memset(p, 0, total);
            }
            return p;
        }
    }
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc("calloc", nmemb * size, NULL);
        void *res = fn(nmemb, size);
        if (res != NULL) {
            spy_live_inc();
        }
        t_in_hook = 0;
        return res;
    }
    return fn(nmemb, size);
}

__attribute__((visibility("default")))
void *realloc(void *ptr, size_t size) {
    if (is_bootstrap_ptr(ptr)) {
        if (size == 0) {
            return NULL;
        }
        size_t old_size = bootstrap_ptr_size(ptr);
        void *p = malloc(size);
        if (p && old_size > 0) {
            memcpy(p, ptr, old_size < size ? old_size : size);
        }
        return p;
    }
    realloc_fn_t fn = (realloc_fn_t)load_sym(&real_realloc_ptr);
    if (!fn) {
        if (t_resolving) {
            return NULL;
        }
        resolve_symbols();
        fn = (realloc_fn_t)load_sym(&real_realloc_ptr);
        if (!fn) {
            return NULL;
        }
    }
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc("realloc", size, NULL);
        void *res = fn(ptr, size);
        if (ptr == NULL) {
            if (res != NULL) {
                spy_live_inc();
            }
        } else if (size == 0 && res == NULL) {
            spy_live_dec();
        }
        t_in_hook = 0;
        return res;
    }
    return fn(ptr, size);
}

__attribute__((visibility("default")))
void *reallocarray(void *ptr, size_t nmemb, size_t size) {
    if (nmemb != 0 && size > SIZE_MAX / nmemb) {
        errno = ENOMEM;
        return NULL;
    }
    if (is_bootstrap_ptr(ptr)) {
        return realloc(ptr, nmemb * size);
    }
    reallocarray_fn_t fn = (reallocarray_fn_t)load_sym(&real_reallocarray_ptr);
    if (!fn) {
        if (!t_resolving) {
            resolve_symbols();
            fn = (reallocarray_fn_t)load_sym(&real_reallocarray_ptr);
        }
        if (!fn) {
            return realloc(ptr, nmemb * size);
        }
    }
    if (t_in_hook == 0) {
        t_in_hook = 1;
        size_t total = nmemb * size;
        spy_record_alloc("reallocarray", total, NULL);
        void *res = fn(ptr, nmemb, size);
        if (ptr == NULL) {
            if (res != NULL) {
                spy_live_inc();
            }
        } else if (total == 0 && res == NULL) {
            spy_live_dec();
        }
        t_in_hook = 0;
        return res;
    }
    return fn(ptr, nmemb, size);
}

__attribute__((visibility("default")))
void free(void *ptr) {
    if (!ptr || is_bootstrap_ptr(ptr)) {
        return;
    }
    free_fn_t fn = (free_fn_t)load_sym(&real_free_ptr);
    if (!fn) {
        if (t_resolving) {
            return;
        }
        resolve_symbols();
        fn = (free_fn_t)load_sym(&real_free_ptr);
    }
    if (fn) {
        if (t_in_hook == 0) {
            t_in_hook = 1;
            spy_record_free();
            fn(ptr);
            t_in_hook = 0;
            return;
        }
        fn(ptr);
    }
}

__attribute__((visibility("default")))
int posix_memalign(void **memptr, size_t alignment, size_t size) {
    posix_memalign_fn_t fn = (posix_memalign_fn_t)load_sym(&real_posix_memalign_ptr);
    if (!fn) {
        if (t_resolving) {
            void *p = bootstrap_alloc_aligned(alignment, size);
            if (!p) {
                return ENOMEM;
            }
            *memptr = p;
            return 0;
        }
        resolve_symbols();
        fn = (posix_memalign_fn_t)load_sym(&real_posix_memalign_ptr);
        if (!fn) {
            void *p = bootstrap_alloc_aligned(alignment, size);
            if (!p) {
                return ENOMEM;
            }
            *memptr = p;
            return 0;
        }
    }
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc("posix_memalign", size, NULL);
        int res = fn(memptr, alignment, size);
        if (res == 0 && (uintptr_t)memptr != 0 && *memptr != NULL) {
            spy_live_inc();
        }
        t_in_hook = 0;
        return res;
    }
    return fn(memptr, alignment, size);
}

__attribute__((visibility("default")))
void *aligned_alloc(size_t alignment, size_t size) {
    aligned_alloc_fn_t fn = (aligned_alloc_fn_t)load_sym(&real_aligned_alloc_ptr);
    if (!fn) {
        if (t_resolving) {
            return bootstrap_alloc_aligned(alignment, size);
        }
        resolve_symbols();
        fn = (aligned_alloc_fn_t)load_sym(&real_aligned_alloc_ptr);
        if (!fn) {
            posix_memalign_fn_t pma_fn =
                (posix_memalign_fn_t)load_sym(&real_posix_memalign_ptr);
            if (pma_fn) {
                void *res = NULL;
                size_t align = alignment >= sizeof(void *) ? alignment : sizeof(void *);
                if (t_in_hook == 0) {
                    t_in_hook = 1;
                    spy_record_alloc("aligned_alloc", size, NULL);
                    int rc = pma_fn(&res, align, size);
                    if (rc == 0 && res != NULL) {
                        spy_live_inc();
                    }
                    t_in_hook = 0;
                    return rc == 0 ? res : NULL;
                }
                return pma_fn(&res, align, size) == 0 ? res : NULL;
            }
            return bootstrap_alloc_aligned(alignment, size);
        }
    }
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc("aligned_alloc", size, NULL);
        void *res = fn(alignment, size);
        if (res != NULL) {
            spy_live_inc();
        }
        t_in_hook = 0;
        return res;
    }
    return fn(alignment, size);
}

__attribute__((visibility("default")))
void *KGEN_CompilerRT_AlignedAlloc(ssize_t alignment, ssize_t size) {
    if (load_sym(&real_kgen_aligned_alloc_ptr) == 0 && !t_resolving) {
        resolve_symbols();
    }
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc("KGEN_CompilerRT_AlignedAlloc", size > 0 ? (size_t)size : 0, NULL);
        void *res = call_real_kgen_aligned_alloc(alignment, size);
        if (res != NULL) {
            spy_live_inc();
        }
        t_in_hook = 0;
        return res;
    }
    return call_real_kgen_aligned_alloc(alignment, size);
}

__attribute__((visibility("default")))
void KGEN_CompilerRT_AlignedFree(void *ptr) {
    if (!ptr || is_bootstrap_ptr(ptr)) {
        return;
    }
    if (load_sym(&real_kgen_aligned_free_ptr) == 0 && load_sym(&real_free_ptr) == 0 && !t_resolving) {
        resolve_symbols();
    }
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_free();
        call_real_kgen_aligned_free(ptr);
        t_in_hook = 0;
        return;
    }
    call_real_kgen_aligned_free(ptr);
}

#endif
