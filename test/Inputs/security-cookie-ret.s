.intel_syntax noprefix
.text
.globl __security_check_cookie
__security_check_cookie:
  ret

.globl ret_across_cookie
ret_across_cookie:
  sub rsp, 0x28
  lea eax, [rcx + 7]
  mov rcx, 0x12345678
  xor rcx, rsp
  call __security_check_cookie
  add rsp, 0x28
  ret
