#if !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <dlfcn.h>
#include <errno.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

static _Atomic uint64_t g_alloc_count = 0;
static _Atomic int g_enabled = 1;
static __thread int t_in_hook = 0;

void perno_alloc_spy_reset(void) {
    atomic_store_explicit(&g_alloc_count, 0, memory_order_seq_cst);
}

uint64_t perno_alloc_spy_count(void) {
    return atomic_load_explicit(&g_alloc_count, memory_order_seq_cst);
}

void perno_alloc_spy_set_enabled(int enabled) {
    atomic_store_explicit(&g_enabled, enabled ? 1 : 0, memory_order_seq_cst);
}

static inline void spy_record_alloc(void) {
    if (atomic_load_explicit(&g_enabled, memory_order_relaxed) != 0) {
        atomic_fetch_add_explicit(&g_alloc_count, 1, memory_order_relaxed);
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
        spy_record_alloc();
        void *res = malloc(size);
        t_in_hook = 0;
        return res;
    }
    return malloc(size);
}

static void *spy_calloc(size_t nmemb, size_t size) {
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc();
        void *res = calloc(nmemb, size);
        t_in_hook = 0;
        return res;
    }
    return calloc(nmemb, size);
}

static void *spy_realloc(void *ptr, size_t size) {
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc();
        void *res = realloc(ptr, size);
        t_in_hook = 0;
        return res;
    }
    return realloc(ptr, size);
}

static int spy_posix_memalign(void **memptr, size_t alignment, size_t size) {
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc();
        int res = posix_memalign(memptr, alignment, size);
        t_in_hook = 0;
        return res;
    }
    return posix_memalign(memptr, alignment, size);
}

static void *spy_KGEN_CompilerRT_AlignedAlloc(ssize_t alignment, ssize_t size) {
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc();
        void *res = KGEN_CompilerRT_AlignedAlloc(alignment, size);
        t_in_hook = 0;
        return res;
    }
    return KGEN_CompilerRT_AlignedAlloc(alignment, size);
}

DYLD_INTERPOSE(spy_malloc, malloc)
DYLD_INTERPOSE(spy_calloc, calloc)
DYLD_INTERPOSE(spy_realloc, realloc)
DYLD_INTERPOSE(spy_posix_memalign, posix_memalign)
DYLD_INTERPOSE(spy_KGEN_CompilerRT_AlignedAlloc, KGEN_CompilerRT_AlignedAlloc)

#else /* Linux / ELF LD_PRELOAD */

typedef void *(*malloc_fn_t)(size_t);
typedef void *(*calloc_fn_t)(size_t, size_t);
typedef void *(*realloc_fn_t)(void *, size_t);
typedef void (*free_fn_t)(void *);
typedef int (*posix_memalign_fn_t)(void **, size_t, size_t);
typedef void *(*kgen_aligned_alloc_fn_t)(ssize_t, ssize_t);

static malloc_fn_t real_malloc = NULL;
static calloc_fn_t real_calloc = NULL;
static realloc_fn_t real_realloc = NULL;
static free_fn_t real_free = NULL;
static posix_memalign_fn_t real_posix_memalign = NULL;
static kgen_aligned_alloc_fn_t real_kgen_aligned_alloc = NULL;

static unsigned char g_bootstrap_buf[16384];
static _Atomic size_t g_bootstrap_off = 0;
static __thread int t_resolving = 0;

static inline int is_bootstrap_ptr(const void *ptr) {
    uintptr_t p = (uintptr_t)ptr;
    uintptr_t lo = (uintptr_t)g_bootstrap_buf;
    uintptr_t hi = lo + sizeof(g_bootstrap_buf);
    return p >= lo && p < hi;
}

static void *bootstrap_alloc(size_t size) {
    size_t aligned = (size + 15) & ~(size_t)15;
    size_t off = atomic_fetch_add_explicit(&g_bootstrap_off, aligned, memory_order_relaxed);
    if (off + aligned <= sizeof(g_bootstrap_buf)) {
        return g_bootstrap_buf + off;
    }
    return NULL;
}

static void resolve_symbols(void) {
    if (t_resolving) {
        return;
    }
    t_resolving = 1;
    if (!real_malloc) {
        real_malloc = (malloc_fn_t)dlsym(RTLD_NEXT, "malloc");
    }
    if (!real_calloc) {
        real_calloc = (calloc_fn_t)dlsym(RTLD_NEXT, "calloc");
    }
    if (!real_realloc) {
        real_realloc = (realloc_fn_t)dlsym(RTLD_NEXT, "realloc");
    }
    if (!real_free) {
        real_free = (free_fn_t)dlsym(RTLD_NEXT, "free");
    }
    if (!real_posix_memalign) {
        real_posix_memalign = (posix_memalign_fn_t)dlsym(RTLD_NEXT, "posix_memalign");
    }
    if (!real_kgen_aligned_alloc) {
        real_kgen_aligned_alloc = (kgen_aligned_alloc_fn_t)dlsym(RTLD_NEXT, "KGEN_CompilerRT_AlignedAlloc");
    }
    t_resolving = 0;
}

__attribute__((visibility("default")))
void *malloc(size_t size) {
    if (!real_malloc) {
        if (t_resolving) {
            return bootstrap_alloc(size);
        }
        resolve_symbols();
        if (!real_malloc) {
            return bootstrap_alloc(size);
        }
    }
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc();
        void *res = real_malloc(size);
        t_in_hook = 0;
        return res;
    }
    return real_malloc(size);
}

__attribute__((visibility("default")))
void *calloc(size_t nmemb, size_t size) {
    if (!real_calloc) {
        size_t total = nmemb * size;
        if (t_resolving) {
            void *p = bootstrap_alloc(total);
            if (p) {
                memset(p, 0, total);
            }
            return p;
        }
        resolve_symbols();
        if (!real_calloc) {
            void *p = bootstrap_alloc(total);
            if (p) {
                memset(p, 0, total);
            }
            return p;
        }
    }
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc();
        void *res = real_calloc(nmemb, size);
        t_in_hook = 0;
        return res;
    }
    return real_calloc(nmemb, size);
}

__attribute__((visibility("default")))
void *realloc(void *ptr, size_t size) {
    if (is_bootstrap_ptr(ptr)) {
        void *p = malloc(size);
        return p;
    }
    if (!real_realloc) {
        resolve_symbols();
        if (!real_realloc) {
            return NULL;
        }
    }
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc();
        void *res = real_realloc(ptr, size);
        t_in_hook = 0;
        return res;
    }
    return real_realloc(ptr, size);
}

__attribute__((visibility("default")))
void free(void *ptr) {
    if (!ptr || is_bootstrap_ptr(ptr)) {
        return;
    }
    if (!real_free) {
        resolve_symbols();
    }
    if (real_free) {
        real_free(ptr);
    }
}

__attribute__((visibility("default")))
int posix_memalign(void **memptr, size_t alignment, size_t size) {
    if (!real_posix_memalign) {
        resolve_symbols();
        if (!real_posix_memalign) {
            return ENOMEM;
        }
    }
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc();
        int res = real_posix_memalign(memptr, alignment, size);
        t_in_hook = 0;
        return res;
    }
    return real_posix_memalign(memptr, alignment, size);
}

__attribute__((visibility("default")))
void *KGEN_CompilerRT_AlignedAlloc(ssize_t alignment, ssize_t size) {
    if (!real_kgen_aligned_alloc) {
        resolve_symbols();
    }
    if (t_in_hook == 0) {
        t_in_hook = 1;
        spy_record_alloc();
        void *res = NULL;
        if (real_kgen_aligned_alloc) {
            res = real_kgen_aligned_alloc(alignment, size);
        } else if (real_posix_memalign) {
            size_t align = alignment > (ssize_t)sizeof(void *) ? (size_t)alignment : sizeof(void *);
            if (real_posix_memalign(&res, align, (size_t)size) != 0) {
                res = NULL;
            }
        }
        t_in_hook = 0;
        return res;
    }
    if (real_kgen_aligned_alloc) {
        return real_kgen_aligned_alloc(alignment, size);
    }
    return NULL;
}

#endif
