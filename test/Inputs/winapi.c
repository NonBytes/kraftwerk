// A loader stub for the emulated Windows environment (lib/Emu/
// WinEnvironment.cpp): it calls APIs whose emulation returns data and checks
// the results. Bit k of the mask passed to the unknown import
// KraftwerkTestResult is set when check k failed, so the emulation stops
// there with the mask in its log. See test/Lift/winapi.test; built into a
// PE with make-pe-from-elf.py --imports KERNEL32.dll:<the names below>.

#define MS __attribute__((ms_abi))
typedef unsigned long long u64;
typedef unsigned short u16;

void __stack_chk_fail(void) { __builtin_trap(); }

enum {
  LoadLibraryA, GetProcAddress, LocalAlloc, LocalFree, GetThreadLocale,
  SetThreadLocale, GetLocaleInfoW, GetVersionExA, GetVersion,
  GetWindowsDirectoryA, GetSystemDirectoryW, GetTempPathW, GetSystemInfo,
  CompareStringW, lstrcmpiA, GetFullPathNameW, CreateEventA,
  WaitForSingleObject, RtlAddFunctionTable, KraftwerkTestResult, NIMPORTS
};
void *__kraftwerk_iat[NIMPORTS + 1] = {0};

typedef MS u64 (*fn0)(void);
typedef MS u64 (*fn1)(u64);
typedef MS u64 (*fn2)(u64, u64);
typedef MS u64 (*fn3)(u64, u64, u64);
typedef MS u64 (*fn4)(u64, u64, u64, u64);
typedef MS u64 (*fn5)(u64, u64, u64, u64, u64);
typedef MS u64 (*fn6)(u64, u64, u64, u64, u64, u64);
#define CALL(n, f, ...) ((fn##n)__kraftwerk_iat[f])(__VA_ARGS__)
#define P(x) ((u64)(x))

static int eqA(const char *a, const char *b) {
  for (; *a == *b; ++a, ++b)
    if (!*a)
      return 1;
  return 0;
}
static int eqW(const u16 *a, const char *b) {
  for (; *a == (u16)*b; ++a, ++b)
    if (!*a)
      return 1;
  return 0;
}

MS void start(void) {
  u64 bad = 0, k = 0;
#define CHECK(c) (bad |= (c) ? 0 : 1ull << k, ++k)
  // 0-1: LocalAlloc gives zeroed memory; LocalFree returns NULL.
  volatile unsigned char *m =
      (volatile unsigned char *)CALL(2, LocalAlloc, 0x40, 64);
  u64 sum = 0;
  for (int i = 0; m && i < 64; ++i)
    sum += m[i];
  CHECK(m && sum == 0);
  CHECK(CALL(1, LocalFree, P(m)) == 0);
  // 2-4: locale.
  CHECK(CALL(0, GetThreadLocale) == 0x409);
  CHECK(CALL(1, SetThreadLocale, 0x409) == 1);
  u16 wbuf[64];
  CHECK(CALL(4, GetLocaleInfoW, 0x409, 2, P(wbuf), 64) == 0);
  // 5-6: version.
  unsigned ver[39] = {sizeof(ver)};
  CHECK(CALL(1, GetVersionExA, P(ver)) == 1 && ver[1] == 10 && ver[3] == 19045);
  CHECK((CALL(0, GetVersion) & 0xff) == 10);
  // 7-10: directories (the length, or the size needed).
  char abuf[64];
  CHECK(CALL(2, GetWindowsDirectoryA, P(abuf), 64) == 10 &&
        eqA(abuf, "C:\\Windows"));
  CHECK(CALL(2, GetWindowsDirectoryA, P(abuf), 3) == 11);
  CHECK(CALL(2, GetSystemDirectoryW, P(wbuf), 64) == 19 &&
        eqW(wbuf, "C:\\Windows\\System32"));
  CHECK(CALL(2, GetTempPathW, 64, P(wbuf)) == 8 && eqW(wbuf, "C:\\Temp\\"));
  // 11: SYSTEM_INFO.
  unsigned si[12];
  for (int i = 0; i < 12; ++i)
    si[i] = 0xAAAAAAAA;
  CALL(1, GetSystemInfo, P(si));
  CHECK((si[0] & 0xffff) == 9 && si[1] == 0x1000 && si[8] == 1 &&
        si[10] == 0x10000);
  // 12-14: comparisons.
  static const u16 upper[] = {'A', 'B', 'C', 0}, lower[] = {'a', 'b', 'c', 0};
  CHECK(CALL(6, CompareStringW, 0x409, 1, P(upper), -1ull, P(lower), -1ull) == 2);
  CHECK(CALL(6, CompareStringW, 0x409, 0, P(upper), 3, P(lower), 3) == 1);
  CHECK((long long)CALL(2, lstrcmpiA, P("abc"), P("ABD")) < 0);
  // 15: a relative name gets C:\ and the file part points at it.
  static const u16 name[] = {'x', '.', 't', 'x', 't', 0};
  u16 *part = 0;
  CHECK(CALL(4, GetFullPathNameW, P(name), 64, P(wbuf), P(&part)) == 8 &&
        eqW(wbuf, "C:\\x.txt") && part == wbuf + 3);
  // 16-17: synchronization, unwind tables.
  u64 ev = CALL(4, CreateEventA, 0, 1, 0, 0);
  CHECK(ev && CALL(2, WaitForSingleObject, ev, ~0u) == 0);
  CHECK(CALL(3, RtlAddFunctionTable, 0, 0, 0) == 1);
  // 18-21: other DLLs through GetProcAddress.
  u64 user32 = CALL(1, LoadLibraryA, P("user32.dll"));
  u64 oleaut = CALL(1, LoadLibraryA, P("oleaut32.dll"));
  u64 shfolder = CALL(1, LoadLibraryA, P("shfolder.dll"));
  fn1 metrics = (fn1)CALL(2, GetProcAddress, user32, P("GetSystemMetrics"));
  CHECK(metrics(0) == 1920 && metrics(1) == 1080);
  fn2 lowerBuf = (fn2)CALL(2, GetProcAddress, user32, P("CharLowerBuffW"));
  u16 mixed[] = {'A', 'b', 'C', 'D', 0};
  CHECK(lowerBuf(P(mixed), 3) == 3 && eqW(mixed, "abcD"));
  fn2 alloc = (fn2)CALL(2, GetProcAddress, oleaut, P("SysAllocStringLen"));
  fn3 realloc = (fn3)CALL(2, GetProcAddress, oleaut, P("SysReAllocStringLen"));
  fn1 len = (fn1)CALL(2, GetProcAddress, oleaut, P("SysStringLen"));
  static const u16 hello[] = {'h', 'e', 'l', 'l', 'o', 0};
  u16 *b = (u16 *)alloc(P(hello), 2);
  int ok = b && len(P(b)) == 2 && ((unsigned *)b)[-1] == 4 && eqW(b, "he");
  ok = ok && realloc(P(&b), P(hello), 5) == 1 && len(P(b)) == 5 &&
       eqW(b, "hello");
  CHECK(ok);
  fn5 folder = (fn5)CALL(2, GetProcAddress, shfolder, P("SHGetFolderPathW"));
  CHECK(folder(0, 0x1a, 0, 0, P(wbuf)) == 0 && eqW(wbuf, "C:\\ProgramData"));
  CALL(1, KraftwerkTestResult, bad);
  __builtin_trap();
}
