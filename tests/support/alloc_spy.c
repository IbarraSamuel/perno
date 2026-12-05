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
#if defined(__linux__)
#include <sys/syscall.h>
#endif

#define ALLOC_SPY_RING_CAP 16

typedef struct {
    _Atomic uint64_t seq;
    uint64_t tid;
    const char *op;
    size_t size;
} alloc_spy_event_t;

static _Atomic uint64_t g_alloc_count = 0;
static _Atomic int g_enabled = 1;
static alloc_spy_event_t g_ring[ALLOC_SPY_RING_CAP];
static _Atomic uint64_t g_ring_write_seq = 0;
static __thread uint64_t t_alloc_count = 0;
static __thread int t_in_hook = 0;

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
    atomic_store_explicit(&g_alloc_count, 0, memory_order_seq_cst);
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
uint64_t perno_alloc_spy_recent_count(void) {
    uint64_t written = atomic_load_explicit(&g_ring_write_seq, memory_order_acquire);
    return written < (uint64_t)ALLOC_SPY_RING_CAP ? written : (uint64_t)ALLOC_SPY_RING_CAP;
}

__attribute__((visibility("default")))
void perno_alloc_spy_dump_recent(void) {
    char buf[192];
    uint64_t total = atomic_load_explicit(&g_ring_write_seq, memory_order_acquire);
    int n = snprintf(
        buf,
        sizeof(buf),
        "[alloc_spy] recent allocations (total_recorded=%llu, showing up to %d):\n",
        (unsigned long long)total,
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
                "  #%llu tid=%llu op=%s size=%zu\n",
                (unsigned long long)seq,
                (unsigned long long)slot->tid,
                op,
                slot->size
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
}

__attribute__((visibility("default")))
uint64_t perno_alloc_spy_thread_count(void) {
    return t_alloc_count;
}

__attribute__((visibility("default")))
void perno_alloc_spy_set_enabled(int enabled) {
    atomic_store_explicit(&g_enabled, enabled ? 1 : 0, memory_order_seq_cst);
}

static inline void spy_record_alloc(const char *op, size_t size) {
    if (atomic_load_explicit(&g_enabled, memory_order_relaxed) != 0) {
        atomic_fetch_add_explicit(&g_alloc_count, 1, memory_order_relaxed);
        t_alloc_count += 1;
        uint64_t idx = atomic_fetch_add_explicit(
            &g_ring_write_seq, 1, memory_order_relaxed
        );
        alloc_spy_event_t *slot = &g_ring[idx & (ALLOC_SPY_RING_CAP - 1)];
        slot->tid = spy_current_tid();
        slot->op = op;
        slot->size = size;
        atomic_store_explicit(&slot->seq, idx + 1, memory_order_release);
    }
}

#if defined(__APPLE__)

/*
 * KGEN_CompilerRT_AlignedAlloc lives in libKGENCompilerRTShared.dylib in
 * Mojo-built binaries; compiled with `-undefined dynamic_lookup` so the
 * interposer links cleanly as a standalone shared library and dyld binds it
 * at process startup when DYLD_INSERT_LIBRARIES is active.
 */
extern void *KGEN_CompilerRT_AlignedAlloc(ssize_t alignment, ssize_t size);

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
        spy_record_alloc("malloc", size);
        void *res = malloc(size);
        t_in_hook = 0;
        return res;
    }
    return malloc(size);
}

static void *spy_calloc(size_t nmemb, size_t size) {
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc("calloc", nmemb * size);
        void *res = calloc(nmemb, size);
        t_in_hook = 0;
        return res;
    }
    return calloc(nmemb, size);
}

static void *spy_realloc(void *ptr, size_t size) {
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc("realloc", size);
        void *res = realloc(ptr, size);
        t_in_hook = 0;
        return res;
    }
    return realloc(ptr, size);
}

static void *spy_reallocf(void *ptr, size_t size) {
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc("reallocf", size);
        void *res = reallocf(ptr, size);
        t_in_hook = 0;
        return res;
    }
    return reallocf(ptr, size);
}

static int spy_posix_memalign(void **memptr, size_t alignment, size_t size) {
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc("posix_memalign", size);
        int res = posix_memalign(memptr, alignment, size);
        t_in_hook = 0;
        return res;
    }
    return posix_memalign(memptr, alignment, size);
}

static void *spy_aligned_alloc(size_t alignment, size_t size) {
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc("aligned_alloc", size);
        void *res = aligned_alloc(alignment, size);
        t_in_hook = 0;
        return res;
    }
    return aligned_alloc(alignment, size);
}

static void *spy_KGEN_CompilerRT_AlignedAlloc(ssize_t alignment, ssize_t size) {
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc("KGEN_CompilerRT_AlignedAlloc", size > 0 ? (size_t)size : 0);
        void *res = KGEN_CompilerRT_AlignedAlloc(alignment, size);
        t_in_hook = 0;
        return res;
    }
    return KGEN_CompilerRT_AlignedAlloc(alignment, size);
}

DYLD_INTERPOSE(spy_malloc, malloc)
DYLD_INTERPOSE(spy_calloc, calloc)
DYLD_INTERPOSE(spy_realloc, realloc)
DYLD_INTERPOSE(spy_reallocf, reallocf)
DYLD_INTERPOSE(spy_posix_memalign, posix_memalign)
DYLD_INTERPOSE(spy_aligned_alloc, aligned_alloc)
DYLD_INTERPOSE(spy_KGEN_CompilerRT_AlignedAlloc, KGEN_CompilerRT_AlignedAlloc)

__attribute__((constructor))
static void perno_alloc_spy_darwin_ctor(void) {
    /*
     * Prevent arm64 libperno_alloc_spy.dylib from propagating into child
     * subprocesses (e.g., Apple-signed arm64e /bin/sh on SIP-disabled CI VMs).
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

static _Atomic uintptr_t real_malloc_ptr = 0;
static _Atomic uintptr_t real_calloc_ptr = 0;
static _Atomic uintptr_t real_realloc_ptr = 0;
static _Atomic uintptr_t real_reallocarray_ptr = 0;
static _Atomic uintptr_t real_free_ptr = 0;
static _Atomic uintptr_t real_posix_memalign_ptr = 0;
static _Atomic uintptr_t real_aligned_alloc_ptr = 0;
static _Atomic uintptr_t real_kgen_aligned_alloc_ptr = 0;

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
        spy_record_alloc("malloc", size);
        void *res = fn(size);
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
        spy_record_alloc("calloc", nmemb * size);
        void *res = fn(nmemb, size);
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
        spy_record_alloc("realloc", size);
        void *res = fn(ptr, size);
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
        spy_record_alloc("reallocarray", nmemb * size);
        void *res = fn(ptr, nmemb, size);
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
        spy_record_alloc("posix_memalign", size);
        int res = fn(memptr, alignment, size);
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
                    spy_record_alloc("aligned_alloc", size);
                    int rc = pma_fn(&res, align, size);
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
        spy_record_alloc("aligned_alloc", size);
        void *res = fn(alignment, size);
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
        spy_record_alloc("KGEN_CompilerRT_AlignedAlloc", size > 0 ? (size_t)size : 0);
        void *res = call_real_kgen_aligned_alloc(alignment, size);
        t_in_hook = 0;
        return res;
    }
    return call_real_kgen_aligned_alloc(alignment, size);
}

#endif
