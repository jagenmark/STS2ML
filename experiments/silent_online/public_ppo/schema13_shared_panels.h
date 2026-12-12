/* Optional Windows sharing for the CPU actor's read-only weight panels.

   Pack locally first, as in the private path. The hash only locates candidate
   pages. A named mutex covers publication, then every actor compares the
   complete local panel before releasing it. Only the local process writes
   its activations, embedding cache and projection cache. */
#ifndef SCHEMA13_SHARED_PANELS_H
#define SCHEMA13_SHARED_PANELS_H

#if !defined(SCHEMA13_TOKEN_PANELS) || !defined(_WIN32)
#error Shared panels require the Windows Schema 13 token kernel
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <bcrypt.h>
#undef OUT

typedef struct {
    HANDLE mapping;
    int status; /* 0 private, 1 publisher, 2 reader */
} PanelShare;

static void detach_panels(PanelShare *share, float **packed)
{
    if (share->mapping) {
        UnmapViewOfFile(*packed);
        CloseHandle(share->mapping);
        *packed = NULL;
        *share = (PanelShare){0};
    }
}

static void share_panels(PanelShare *share, float **packed, size_t bytes)
{
    if (!bytes || bytes > MAXDWORD) return;
    unsigned char digest[32];
    BCRYPT_ALG_HANDLE sha = NULL;
    if (BCryptOpenAlgorithmProvider(&sha, BCRYPT_SHA256_ALGORITHM, NULL, 0) < 0) return;
    NTSTATUS result = BCryptHash(sha, NULL, 0, (PUCHAR)*packed, (ULONG)bytes, digest, sizeof(digest));
    BCryptCloseAlgorithmProvider(sha, 0);
    if (result < 0) return;

    static const char hex[] = "0123456789abcdef";
    static const char prefix[] = "Local\\STS2ML-s13-v1-";
    char name[sizeof(prefix) + 2 * sizeof(digest) + 1] = {0};
    memcpy(name, prefix, sizeof(prefix) - 1);
    for (size_t i = 0; i < sizeof(digest); ++i) {
        name[sizeof(prefix) + 2*i] = hex[digest[i] >> 4];
        name[sizeof(prefix) + 2*i + 1] = hex[digest[i] & 15];
    }
    name[sizeof(prefix) - 1] = 'L';
    HANDLE lock = CreateMutexA(NULL, FALSE, name);
    if (!lock) return;
    DWORD waited = WaitForSingleObject(lock, 250);
    if (waited == WAIT_OBJECT_0 || waited == WAIT_ABANDONED) {
        name[sizeof(prefix) - 1] = 'W';
        HANDLE mapping = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE,
                                            0, (DWORD)bytes, name);
        if (mapping) {
            int created = GetLastError() != ERROR_ALREADY_EXISTS;
            if (created) {
                void *dst = MapViewOfFile(mapping, FILE_MAP_WRITE, 0, 0, bytes);
                if (dst) {
                    memcpy(dst, *packed, bytes);
                    UnmapViewOfFile(dst);
                }
            }
            float *view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, bytes);
            if (view && !memcmp(view, *packed, bytes)) {
                _aligned_free(*packed);
                *packed = view;
                *share = (PanelShare){mapping, created ? 1 : 2};
            } else {
                if (view) UnmapViewOfFile(view);
                CloseHandle(mapping);
            }
        }
        ReleaseMutex(lock);
    }
    CloseHandle(lock);
}
#endif
