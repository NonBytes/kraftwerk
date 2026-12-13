extern int helper_add(int a, int b);
extern int ext_sink(int v);

int compute_and_send(int x) {
  int sum = helper_add(x, 42);
  return ext_sink(sum);
}
