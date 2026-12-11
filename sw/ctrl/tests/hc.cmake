# sw/ctrl/tests/hc.cmake — tests of the Qwen4 kinds HC_MIX (0x23), HC_POST (0x24) and PLE_GATE (0x27) (docs/design/06-software-verification.md
# "SW" §7.5, SW-122, SW-123, §10.2). Included by sw/ctrl/host/CMakeLists.txt (main project, after elem.cmake). Every test has label fw.
#
#   fw_kernels_hc_rv_t<N>     the kinds in tsr-fw.elf on tsr_rv through the graph executor at T_MAX N (1, 4, 8): the Qwen4 decode shapes (the
#                             mixer in its three modes, the combine, the PLE gate), prefill shapes of both weight formats, a 512 KiB SPM
#                             (tiles), NaN / inf / subnormal inputs in the combine and the gate; 4 schedules, race fatal, every output row bit-exact
#                             against sw/ctrl/ref/hc_ref.cpp, SW §4.7 observables equal, written DRAM = the output rows (test_fw_hc_rv.cpp)
#   fw_kernels_hc_rv_errors   refused records (BAD_RECORD, SCRATCH)
#   fw_kernels_hc_host        (host build under ASan + UBSan) the planners against their rules: refusals, the tiling on a grid of shapes and budgets,
#                             the block of an HC_MIX tile against the regions laid out in it (test_fw_hc_host.cpp; no simulator)
#   fw_kernels_hc_ggml        (TSR_WITH_LLAMA) the reference's numerics against the pinned ggml-cpu DSV4_HC_PRE / DSV4_HC_POST and the PLE gate chain,
#                             with zeros, tiny sums, infinities and NaNs (test_fw_hc_ggml.cpp)

if (NOT TARGET tsr_fw_ref)
    return()
endif()
set(_hc_dir ${TSR_CTRL_DIR}/tests)
set(_hc_inc ${TSR_CTRL_INCLUDE_DIR} ${TSR_CTRL_DIR}/ref ${TESSERACT_ROOT}/sw/sim ${TESSERACT_ROOT}/sw/sim/include ${TSR_FW_SIM_TESTS_DIR})

function(_tsr_hc_cxx tgt)
    set_target_properties(${tgt} PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    target_compile_options(${tgt} PRIVATE ${TSR_FP_FLAGS} -Wall -Wextra -Wno-unused-function)
    target_include_directories(${tgt} PRIVATE ${_hc_inc})
endfunction()

add_library(tsr_fw_hc_ref STATIC ${TSR_CTRL_DIR}/ref/hc_ref.cpp)
set_target_properties(tsr_fw_hc_ref PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
target_compile_options(tsr_fw_hc_ref PRIVATE ${TSR_FP_FLAGS} -Wall -Wextra -Wshadow)
target_include_directories(tsr_fw_hc_ref PUBLIC ${TSR_CTRL_DIR}/ref ${TSR_CTRL_INCLUDE_DIR})
target_link_libraries(tsr_fw_hc_ref PUBLIC tsr_ref tsr_fw_ref)

add_executable(test_fw_hc_rv ${_hc_dir}/test_fw_hc_rv.cpp)
_tsr_hc_cxx(test_fw_hc_rv)
target_link_libraries(test_fw_hc_rv PRIVATE tsr_fw_hc_ref tsr_sim tsr_ref Threads::Threads m)
add_dependencies(test_fw_hc_rv tsr_fw)
foreach (_t 1 4 8)
    add_test(NAME fw_kernels_hc_rv_t${_t} COMMAND test_fw_hc_rv ${TSR_FW_ELF} suite --tmax ${_t})
    set_tests_properties(fw_kernels_hc_rv_t${_t} PROPERTIES LABELS fw TIMEOUT 1800 SKIP_RETURN_CODE 77)
endforeach()
add_test(NAME fw_kernels_hc_rv_errors COMMAND test_fw_hc_rv ${TSR_FW_ELF} errors)
set_tests_properties(fw_kernels_hc_rv_errors PROPERTIES LABELS fw TIMEOUT 300 SKIP_RETURN_CODE 77)

# --- the planners under ASan + UBSan (no simulator) -------------------------------------------------
add_executable(test_fw_hc_host ${_hc_dir}/test_fw_hc_host.cpp)
set_target_properties(test_fw_hc_host PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_compile_options(test_fw_hc_host PRIVATE -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=undefined -Wall -Wextra)
target_link_options(test_fw_hc_host PRIVATE -fsanitize=address,undefined)
target_include_directories(test_fw_hc_host PRIVATE ${TSR_CTRL_INCLUDE_DIR})
add_test(NAME fw_kernels_hc_host COMMAND test_fw_hc_host)
set_tests_properties(fw_kernels_hc_host PROPERTIES LABELS fw TIMEOUT 300)

# --- the reference against the pinned ggml-cpu (VU §6.9) ---------------------------------------------
# ggml-cpu is defined later in the top-level project (third_party/llama.cpp); target names resolve at generate time.
if (TSR_WITH_LLAMA)
    add_executable(test_fw_hc_ggml ${_hc_dir}/test_fw_hc_ggml.cpp)
    _tsr_hc_cxx(test_fw_hc_ggml)
    target_include_directories(test_fw_hc_ggml SYSTEM PRIVATE ${TESSERACT_ROOT}/third_party/llama.cpp/ggml/include)
    target_link_libraries(test_fw_hc_ggml PRIVATE tsr_fw_hc_ref tsr_ref ggml-cpu ggml-base Threads::Threads m)
    add_test(NAME fw_kernels_hc_ggml COMMAND test_fw_hc_ggml)
    set_tests_properties(fw_kernels_hc_ggml PROPERTIES LABELS fw TIMEOUT 300)
endif()
