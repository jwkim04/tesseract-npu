# sw/ctrl/tests/qsa.cmake — the QSA kinds QSA_SCORE (0x25) and QSA_SELECT (0x26) (docs/design/06-software-verification.md
# "SW" §7.2, §7.5, §10.2; SW-124 to SW-126). Included by sw/ctrl/host/CMakeLists.txt (main project, after moe.cmake).
# Every test has label fw.
#
#   fw_qsa_rv_<group>   the kinds in tsr-fw.elf on tsr_rv through the graph executor (test_fw_qsa_rv.cpp), groups select,
#                       score, both and errors (records the kernel refuses), each at T_MAX 1, 4 and 8: the fixed schedule and random ones, TSR_SIM_RACE fatal,
#                       the planes and rows bit-exact against sw/ctrl/ref/qsa_ref.cpp, the selection also against a
#                       brute-force top-K, SW §4.7 observables equal, no write outside the planes and rows
#   fw_qsa_plan         the planners (plan_qsa.hpp) against hand-computed shapes and the refused records (test_fw_qsa_plan.cpp)

if (NOT TARGET tsr_fw_ref)
    return()
endif()
set(_qs_dir ${TSR_CTRL_DIR}/tests)
set(_qs_inc ${TSR_CTRL_INCLUDE_DIR} ${TSR_CTRL_DIR}/ref ${TESSERACT_ROOT}/sw/sim ${TESSERACT_ROOT}/sw/sim/include
            ${TSR_FW_SIM_TESTS_DIR})

function(_tsr_qs_cxx tgt)
    set_target_properties(${tgt} PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    target_compile_options(${tgt} PRIVATE ${TSR_FP_FLAGS} -Wall -Wextra -Wno-unused-function)
    target_include_directories(${tgt} PRIVATE ${_qs_inc})
endfunction()

# The host reference of the two kinds (tests only; the backend's tests link it through tsr_opl_ref).
add_library(tsr_fw_qsa_ref STATIC ${TSR_CTRL_DIR}/ref/qsa_ref.cpp ${TSR_CTRL_DIR}/ref/rmsnorm_ref.cpp)
set_target_properties(tsr_fw_qsa_ref PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF
                      POSITION_INDEPENDENT_CODE ON)
target_compile_options(tsr_fw_qsa_ref PRIVATE ${TSR_FP_FLAGS} -Wall -Wextra -Wshadow)
target_include_directories(tsr_fw_qsa_ref PUBLIC ${TSR_CTRL_DIR}/ref ${TSR_CTRL_INCLUDE_DIR} ${TESSERACT_ROOT}/sw/sim/include)
target_link_libraries(tsr_fw_qsa_ref PUBLIC tsr_fw_ref tsr_ref)

add_executable(test_fw_qsa_rv ${_qs_dir}/test_fw_qsa_rv.cpp)
_tsr_qs_cxx(test_fw_qsa_rv)
target_link_libraries(test_fw_qsa_rv PRIVATE tsr_fw_qsa_ref tsr_fw_ref tsr_sim tsr_ref Threads::Threads m)
add_dependencies(test_fw_qsa_rv tsr_fw)
set(_qs_groups select score both errors)
if (TSR_WITH_LLAMA)       # the group cpu runs ggml-cpu on the layer of llama.cpp (the targets of third_party/llama.cpp, defined later)
    target_compile_definitions(test_fw_qsa_rv PRIVATE TSR_QSA_WITH_GGML)
    target_include_directories(test_fw_qsa_rv PRIVATE ${TESSERACT_ROOT}/third_party/llama.cpp/ggml/include)
    target_link_libraries(test_fw_qsa_rv PRIVATE ggml-base ggml-cpu)
    list(APPEND _qs_groups cpu)
endif()
foreach(_g ${_qs_groups})
    add_test(NAME fw_qsa_rv_${_g} COMMAND test_fw_qsa_rv ${TSR_FW_ELF} suite ${_g})
    set_tests_properties(fw_qsa_rv_${_g} PROPERTIES LABELS fw TIMEOUT 1800 SKIP_RETURN_CODE 77)
endforeach()

add_executable(test_fw_qsa_plan ${_qs_dir}/test_fw_qsa_plan.cpp)
_tsr_qs_cxx(test_fw_qsa_plan)
add_test(NAME fw_qsa_plan COMMAND test_fw_qsa_plan)
set_tests_properties(fw_qsa_plan PROPERTIES LABELS fw TIMEOUT 60)
