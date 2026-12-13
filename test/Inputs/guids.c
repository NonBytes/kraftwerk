#include <stdint.h>

typedef struct {
  uint32_t Data1;
  uint16_t Data2;
  uint16_t Data3;
  uint8_t Data4[8];
} WinGuid;

// 95fd18d2-74dd-4d7c-aa1b-0b51827665d6
static const WinGuid kGuid0 = {
    0x95fd18d2u, 0x74dd, 0x4d7c, {0xaa, 0x1b, 0x0b, 0x51, 0x82, 0x76, 0x65, 0xd6}};

// 026b010c-06c3-4cdd-bbcb-43f229db1cff
static const WinGuid kGuid1 = {
    0x026b010cu, 0x06c3, 0x4cdd, {0xbb, 0xcb, 0x43, 0xf2, 0x29, 0xdb, 0x1c, 0xff}};

// IID_IUnknown: 00000000-0000-0000-c000-000000000046
static const WinGuid kIUnknown = {
    0x00000000u, 0x0000, 0x0000, {0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46}};

// Textual GUID string (FOLDERID_Downloads)
static const char kGuidStr[] = "{374de290-123f-4565-9164-39c4925e467b}";

const void *use_guid0(void) { return &kGuid0; }
const void *use_guid1(void) { return &kGuid1; }
const void *use_iunknown(void) { return &kIUnknown; }
const char *use_guid_str(void) { return kGuidStr; }
