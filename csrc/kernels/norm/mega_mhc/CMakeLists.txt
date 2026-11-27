# Author-owned options; this file and local .cmake includes are hashed by the framework.
function(flashinfer_configure_host target)
  target_compile_options(${target} PRIVATE -Wno-deprecated-declarations)
endfunction()

function(flashinfer_configure_kernel target)
  # The imported kernel relies on compiler-inserted V-V ordering for several
  # same-UB-stage buffers, so auto-sync must stay enabled.
  flashinfer_kernel_compile_options(${target} -O2 --cce-auto-sync=on -Wno-deprecated-declarations)
endfunction()
