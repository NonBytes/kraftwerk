// Instantiates the semantics generated from RISCVSemantics.td and the
// opcode-indexed dispatch table (opcode numbers come from the linked LLVM;
// the generated code only knows names).
#include "kraftwerk/Target/RISCV/SemBuilder.h"

#include <mutex>
#include <vector>

using namespace kraftwerk::rv;
using mlir::Value;
using FlagOp = kraftwerk::mach::FlagOp;

#include "RISCVSemantics.inc"

bool kraftwerk::rv::liftSemantics(SemBuilder &sb, Decoder &dec,
                                  unsigned opcode) {
  using Fn = bool (*)(SemBuilder &);
  static std::vector<Fn> table;
  static std::once_flag once;
  std::call_once(once, [&] {
    table.assign(dec.numOpcodes(), nullptr);
    for (const Entry &e : kEntries)
      if (auto opc = dec.opcodeNamed(e.name))
        table[*opc] = e.fn;
  });
  return opcode < table.size() && table[opcode] && table[opcode](sb);
}
