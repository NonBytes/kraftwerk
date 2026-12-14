#include "kraftwerk/Target/RISCV/MachineState.h"

using namespace mlir;

namespace kraftwerk::rv {

SmallVector<Value> MachineState::flatten() const {
  SmallVector<Value> out;
  out.append(x.begin(), x.end());
  out.append(f.begin(), f.end());
  out.push_back(frm);
  out.append(v.begin(), v.end());
  out.push_back(vl);
  out.push_back(vtype);
  out.push_back(mem);
  return out;
}

MachineState MachineState::fromRange(ValueRange values) {
  assert(values.size() == kNumStateValues && "bad state arity");
  MachineState s;
  unsigned i = 0;
  for (auto &v : s.x)
    v = values[i++];
  for (auto &v : s.f)
    v = values[i++];
  s.frm = values[i++];
  for (auto &x : s.v)
    x = values[i++];
  s.vl = values[i++];
  s.vtype = values[i++];
  s.mem = values[i];
  return s;
}

} // namespace kraftwerk::rv
