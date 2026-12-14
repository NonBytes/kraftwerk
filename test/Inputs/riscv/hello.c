// A small Android program for the RISC-V NDK test: imports through the PLT,
// a string, a global and a pointer table (relocated through .relr.dyn).
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
int counter = 5;
static const char *names[] = {"alpha", "beta", "gamma"};
int pick(int i) { return (int)strlen(names[i % 3]) + counter; }
int main(int argc, char **argv) {
  char buf[64];
  snprintf(buf, sizeof buf, "%s-%d", argv[0], argc);
  puts(buf);
  counter += argc;
  return pick(argc) + atoi(argc > 1 ? argv[1] : "3");
}
