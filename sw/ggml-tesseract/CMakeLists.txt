# sw/ggml-tesseract — tests of the ggml-tesseract backend.
#
# The backend library itself (target ggml-tesseract) is built inside llama.cpp's ggml tree:
# third_party/patches/0001-ggml-tesseract.patch adds ggml/src/ggml-tesseract/CMakeLists.txt,
# which includes ./sources.cmake. This directory is added by the top-level CMakeLists after
# third_party/llama.cpp, so the ggml targets exist here.

if (NOT DEFINED TSR_FP_FLAGS)
    set(TSR_FP_FLAGS -ffp-contract=off -fno-fast-math)
endif()

# Allocator, SPM tiling, OPL builder and cache (the tsr_lower library, lower.cmake), no ggml and no
# device needed (docs/design/06-software-verification.md §10.2: ggml_tesseract_units).
add_executable(test-tsr-backend-units tests/test-tsr-backend-units.cpp)
target_link_libraries(test-tsr-backend-units PRIVATE tsr_lower tsr_ref)
target_compile_features(test-tsr-backend-units PRIVATE cxx_std_17)
target_compile_options(test-tsr-backend-units PRIVATE ${TSR_FP_FLAGS} -Wall -Wextra)
set_target_properties(test-tsr-backend-units PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME ggml_tesseract_units COMMAND test-tsr-backend-units)
# the M7 builder (tsr-build.cpp: the records of ggml nodes, supports_op M7, fusion,
# the graph key; SW §9.3) is ggml-aware but device-free: the unit tests compile it with ggml-base
# when it exists (fusion, dependencies of views, the preload table, the plan key, supports_op against
# the planners), else they test the ggml-free parts only.
if (TARGET ggml-base)
    target_sources(test-tsr-backend-units PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tsr-build.cpp ${CMAKE_CURRENT_SOURCE_DIR}/tsr-weights.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/tsr-qsa-match.cpp ${CMAKE_CURRENT_SOURCE_DIR}/tsr-graph-index.cpp)
    target_include_directories(test-tsr-backend-units PRIVATE
        ${TESSERACT_ROOT}/third_party/llama.cpp/ggml/include ${TESSERACT_ROOT}/third_party/llama.cpp/ggml/src)
    target_link_libraries(test-tsr-backend-units PRIVATE ggml-base)
    target_compile_definitions(test-tsr-backend-units PRIVATE TSR_UNITS_BUILD=1)
endif()

# KV-cache buffers (tsr-kvbuf: planes, conversion, state save / load) and the mask-summary
# producer (tsr-msum: MSUM, f32 copies, readers, promotion) on a host image of the channels (SW §9.3 M7).
add_executable(test-tsr-kvbuf tests/test-tsr-kvbuf.cpp)
target_link_libraries(test-tsr-kvbuf PRIVATE tsr_lower tsr_ref)
target_compile_features(test-tsr-kvbuf PRIVATE cxx_std_17)
target_compile_options(test-tsr-kvbuf PRIVATE ${TSR_FP_FLAGS} -Wall -Wextra)
set_target_properties(test-tsr-kvbuf PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME ggml_tesseract_kvbuf COMMAND test-tsr-kvbuf)

# Tesseract Pivot's core (tsr-pivot: the machine model, the hoist search, the validator; no ggml, no device):
# hand-built graphs with their expected orders, the model's arithmetic, and random DAGs (valid order, never slower,
# a fixed point, deterministic, the recorded gains replayed), and the time of a graph of 3000 units.
add_executable(test-tsr-pivot tests/test-tsr-pivot.cpp)
target_link_libraries(test-tsr-pivot PRIVATE tsr_lower)
target_compile_features(test-tsr-pivot PRIVATE cxx_std_17)
target_compile_options(test-tsr-pivot PRIVATE ${TSR_FP_FLAGS} -Wall -Wextra)
set_target_properties(test-tsr-pivot PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME ggml_tesseract_pivot COMMAND test-tsr-pivot)

# Tesseract Pivot's ggml adapter (tsr-pivot-graph: units from nodes, the order constraints, the costs, the node validator) on
# shape-only graphs in llama.cpp's node order (Gemma 4 26B-A4B and Qwen3.8 27B layers): needs ggml-base, like the builder tests.
if (TARGET ggml-base)
    add_executable(test-tsr-pivot-graph tests/test-tsr-pivot-graph.cpp tsr-pivot-graph.cpp tsr-build.cpp tsr-weights.cpp tsr-qsa-match.cpp tsr-graph-index.cpp)
    target_link_libraries(test-tsr-pivot-graph PRIVATE tsr_lower ggml-base)
    target_include_directories(test-tsr-pivot-graph PRIVATE
        ${TESSERACT_ROOT}/third_party/llama.cpp/ggml/include ${TESSERACT_ROOT}/third_party/llama.cpp/ggml/src)
    target_compile_features(test-tsr-pivot-graph PRIVATE cxx_std_17)
    target_compile_options(test-tsr-pivot-graph PRIVATE ${TSR_FP_FLAGS} -Wall -Wextra)
    set_target_properties(test-tsr-pivot-graph PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME ggml_tesseract_pivot_graph COMMAND test-tsr-pivot-graph)
    # TSR_PIVOT_GATE=0: the gate rules of a Gated DeltaNet layer with a merged beta / alpha product (PV-22, PV-23) are off
    add_test(NAME ggml_tesseract_pivot_graph_gate0 COMMAND test-tsr-pivot-graph gate0)
    set_tests_properties(ggml_tesseract_pivot_graph_gate0 PROPERTIES ENVIRONMENT "TSR_PIVOT_GATE=0")
endif()

# The meaning of the replay node (SW-112): ggml_gated_delta_net_ext on the CPU backend against the plain recurrence run over the pending
# tokens and then the new ones, bit for bit.
if (TARGET ggml-base AND TARGET ggml-cpu)
    add_executable(test-tsr-gdn-replay tests/test-tsr-gdn-replay.cpp)
    target_link_libraries(test-tsr-gdn-replay PRIVATE ggml ggml-base ggml-cpu)
    target_include_directories(test-tsr-gdn-replay PRIVATE ${TESSERACT_ROOT}/third_party/llama.cpp/ggml/include)
    target_compile_features(test-tsr-gdn-replay PRIVATE cxx_std_17)
    target_compile_options(test-tsr-gdn-replay PRIVATE -Wall -Wextra)
    set_target_properties(test-tsr-gdn-replay PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME ggml_tesseract_gdn_replay_cpu COMMAND test-tsr-gdn-replay)
endif()

# The launcher on a device (TSR_DEVICE, default sim; the build's firmware image): a list with a JOIN
# and an ACC_DST record against the spec model, an OPL cache hit, a TILE_ERR (DRAM_RANGE in op 1)
# and a KERNEL_ERR (BAD_RECORD) answer mapped to their op and named, then a valid list again.
add_executable(test-tsr-opl-launch tests/test-tsr-opl-launch.cpp)
target_link_libraries(test-tsr-opl-launch PRIVATE tsr_lower tsr_ref)
target_compile_features(test-tsr-opl-launch PRIVATE cxx_std_17)
target_compile_options(test-tsr-opl-launch PRIVATE ${TSR_FP_FLAGS} -Wall -Wextra)
set_target_properties(test-tsr-opl-launch PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME ggml_tesseract_opl_launch COMMAND test-tsr-opl-launch)
add_test(NAME ggml_tesseract_opl_launch_mock COMMAND test-tsr-opl-launch)
set_tests_properties(ggml_tesseract_opl_launch PROPERTIES ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal")
set_tests_properties(ggml_tesseract_opl_launch_mock PROPERTIES ENVIRONMENT
    "TSR_DEVICE=mock;TSR_SIM_RACE=fatal;TSR_MOCK_DMA_ALIGN=64;TSR_MOCK_DMA_CHUNK_KIB=64")

# The matcher of Qwen4's indexer region (tsr-qsa-match): graphs built with ggml as llama.cpp's build_qsa_sel builds them, the
# nodes the QSA kinds replace, and the refusals. Needs ggml-base only (no device).
if (TARGET ggml-base)
    add_executable(test-tsr-qsa-match tests/test-tsr-qsa-match.cpp tsr-qsa-match.cpp tsr-graph-index.cpp)
    target_link_libraries(test-tsr-qsa-match PRIVATE tsr_lower tsr_ref ggml-base)
    target_include_directories(test-tsr-qsa-match PRIVATE ${TESSERACT_ROOT}/third_party/llama.cpp/ggml/include ${TESSERACT_ROOT}/third_party/llama.cpp/ggml/src ${TESSERACT_ROOT}/sw/ctrl/include)
    target_compile_features(test-tsr-qsa-match PRIVATE cxx_std_17)
    target_compile_options(test-tsr-qsa-match PRIVATE -Wall -Wextra)
    set_target_properties(test-tsr-qsa-match PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME ggml_tesseract_qsa_match COMMAND test-tsr-qsa-match)
endif()

# The framework-free encoders of every kind (tsr-kinds.h) and the reference executor (sw/ctrl/ref/opl_ref.hpp, tsr_opl_ref): lists built
# with the encoders run on the device (TSR_DEVICE, default sim) and compared bit for bit with opl_exec and with the per-kind
# references called directly; a decoder layer of Qwen2.5-0.5B's shape as one list; negative controls. No ggml.
add_executable(test-tsr-kinds tests/test-tsr-kinds.cpp)
target_link_libraries(test-tsr-kinds PRIVATE tsr_lower tsr_opl_ref tsr_ref)
target_compile_features(test-tsr-kinds PRIVATE cxx_std_17)
target_compile_options(test-tsr-kinds PRIVATE ${TSR_FP_FLAGS} -Wall -Wextra)
set_target_properties(test-tsr-kinds PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME ggml_tesseract_kinds COMMAND test-tsr-kinds)
set_tests_properties(ggml_tesseract_kinds PROPERTIES ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_THREADS=4;TSR_SIM_RACE=fatal" TIMEOUT 1800)
add_test(NAME ggml_tesseract_kinds_tmax4 COMMAND test-tsr-kinds)
set_tests_properties(ggml_tesseract_kinds_tmax4 PROPERTIES ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_TMAX=4;TSR_SIM_THREADS=4;TSR_SIM_RACE=fatal" TIMEOUT 1800)
add_test(NAME ggml_tesseract_kinds_tmax8 COMMAND test-tsr-kinds)
set_tests_properties(ggml_tesseract_kinds_tmax8 PROPERTIES ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_TMAX=8;TSR_SIM_THREADS=4;TSR_SIM_RACE=fatal" TIMEOUT 1800)

if (TARGET ggml AND TARGET ggml-tesseract)
    # The ctests below are the MUL_MAT end-to-end tests (docs/design/06-software-verification.md
    # §10.2): every MUL_MAT goes through an op list and the firmware's `graph` kernel
    # (TSR_IMAGE: the build's image), on the sim transport unless TSR_DEVICE says otherwise, with the
    # simulator's race detector fatal (SW §4.6: ctest uses fatal).

    # End-to-end through the ggml API on the transport selected by TSR_DEVICE (default sim).
    add_executable(test-ggml-tesseract tests/test-ggml-tesseract.cpp)
    target_include_directories(test-ggml-tesseract PRIVATE
        ${TESSERACT_ROOT}/third_party/llama.cpp/ggml/src)          # ggml-quants.h (quantize_row_q8_0_ref)
    target_link_libraries(test-ggml-tesseract PRIVATE ggml ggml-base tsr_ref)
    target_compile_features(test-ggml-tesseract PRIVATE cxx_std_17)
    target_compile_options(test-ggml-tesseract PRIVATE ${TSR_FP_FLAGS} -Wall -Wextra)
    set_target_properties(test-ggml-tesseract PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    add_test(NAME ggml_tesseract_e2e       COMMAND test-ggml-tesseract)
    set_tests_properties(ggml_tesseract_e2e PROPERTIES ENVIRONMENT "TSR_SIM_RACE=fatal")
    # SW-88: a matrix whose T_MAX tokens do not fit one tile of the planner is stored in row blocks (one MUL_MAT record each);
    # the debug log says so, and the cases above (head N = 131072 at T = 4, 1 and a split upload) are bit-exact
    add_test(NAME ggml_tesseract_head_blocks COMMAND sh -c "TSR_DEBUG=1 $<TARGET_FILE:test-ggml-tesseract> 2>&1 | grep -q 'in 2 row blocks of 65536 rows'")
    set_tests_properties(ggml_tesseract_head_blocks PROPERTIES ENVIRONMENT "TSR_SIM_TMAX=4;TSR_SIM_RACE=fatal" TIMEOUT 600)
    # SW-97: the logit soft cap of a head stored in row blocks (tests/test-tsr-headcap.cpp), in the default lowering (deferred blocks, the cap per
    # block slice), with TSR_MM_DEFER=0 and with TSR_HEAD_SPLIT=0: the logits are byte for byte the same, and the records of the launch are
    # the expected ones (tests/check_headcap.py on TSR_DEBUG=2). The lists cut after 5 records (TSR_OPL_SPLIT) cut inside the group. The _fault
    # tests (TSR_TEST_CAP_FAULT: a slice one line off, a slice 16 elements short) must fail the byte comparison.
    add_executable(test-tsr-headcap tests/test-tsr-headcap.cpp)
    target_link_libraries(test-tsr-headcap PRIVATE ggml ggml-base)
    target_compile_features(test-tsr-headcap PRIVATE cxx_std_17)
    target_compile_options(test-tsr-headcap PRIVATE ${TSR_FP_FLAGS} -Wall -Wextra)
    set_target_properties(test-tsr-headcap PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    find_package(Python3 COMPONENTS Interpreter)
    if (Python3_Interpreter_FOUND)
        set(_hc_dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/headcap)
        set(_hc_bin $<TARGET_FILE:test-tsr-headcap>)
        set(_hc_env "TSR_SIM_TMAX=4 TSR_SIM_RACE=fatal TSR_DEVICE=sim")
        # name | extra environment | what the records must be
        add_test(NAME ggml_tesseract_headcap
                 COMMAND sh -c "set -e; mkdir -p ${_hc_dir}; export ${_hc_env}; \
                     TSR_DEBUG=2 ${_hc_bin} ${_hc_dir}/new.bin > ${_hc_dir}/new.log 2>&1; \
                     TSR_MM_DEFER=0 TSR_DEBUG=2 ${_hc_bin} ${_hc_dir}/nodefer.bin > ${_hc_dir}/nodefer.log 2>&1; \
                     TSR_HEAD_SPLIT=0 TSR_DEBUG=2 ${_hc_bin} ${_hc_dir}/whole.bin > ${_hc_dir}/whole.log 2>&1; \
                     TSR_OPL_SPLIT=5 TSR_DEBUG=2 ${_hc_bin} ${_hc_dir}/cut.bin > ${_hc_dir}/cut.log 2>&1; \
                     cmp ${_hc_dir}/new.bin ${_hc_dir}/nodefer.bin; cmp ${_hc_dir}/new.bin ${_hc_dir}/whole.bin; \
                     cmp ${_hc_dir}/new.bin ${_hc_dir}/cut.bin; \
                     rm -rf ${_hc_dir}/plan; mkdir -p ${_hc_dir}/plan; TSR_DUMP_PLAN=${_hc_dir}/plan ${_hc_bin} > /dev/null 2>&1; \
                     ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_headcap.py plan ${_hc_dir}/plan; \
                     rm -rf ${_hc_dir}/dump; mkdir -p ${_hc_dir}/dump; \
                     TSR_DUMP_RE='result_output_pre|cap_scale_in|cap_tanh|result_output' TSR_DUMP_DIR=${_hc_dir}/dump ${_hc_bin} > /dev/null 2> ${_hc_dir}/dump.log; \
                     ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_headcap.py dump ${_hc_dir}/dump.log; \
                     ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_headcap.py new ${_hc_dir}/new.log; \
                     ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_headcap.py nodefer ${_hc_dir}/nodefer.log; \
                     ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_headcap.py whole ${_hc_dir}/whole.log; \
                     ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_headcap.py cut ${_hc_dir}/cut.log")
        set_tests_properties(ggml_tesseract_headcap PROPERTIES TIMEOUT 1800)
        foreach (_f 1 2)
            add_test(NAME ggml_tesseract_headcap_fault${_f}
                     COMMAND sh -c "set -e; export ${_hc_env}; mkdir -p ${_hc_dir}; \
                         if TSR_TEST_CAP_FAULT=${_f} ${_hc_bin} ${_hc_dir}/fault${_f}.bin > ${_hc_dir}/fault${_f}.log 2>&1; then exit 1; fi; \
                         grep -q 'FAIL .*NMSE vs the CPU' ${_hc_dir}/fault${_f}.log; \
                         TSR_MM_DEFER=0 ${_hc_bin} ${_hc_dir}/ref${_f}.bin > /dev/null 2>&1; \
                         ! cmp -s ${_hc_dir}/fault${_f}.bin ${_hc_dir}/ref${_f}.bin")
            set_tests_properties(ggml_tesseract_headcap_fault${_f} PROPERTIES TIMEOUT 1800)
        endforeach()
    endif()
    add_test(NAME ggml_tesseract_e2e_tmax8 COMMAND test-ggml-tesseract)
    set_tests_properties(ggml_tesseract_e2e_tmax8 PROPERTIES ENVIRONMENT "TSR_SIM_TMAX=8;TSR_SIM_RACE=fatal")
    # Every activation buffer in host memory and a 64 KiB IO stage: every MUL_MAT takes the
    # staged path (src1 host -> stage, dst stage -> host) and the larger ones run in several
    # T tiles (one launch each); the same bit-exact checks must hold.
    add_test(NAME ggml_tesseract_e2e_hosted       COMMAND test-ggml-tesseract)
    set_tests_properties(ggml_tesseract_e2e_hosted PROPERTIES ENVIRONMENT "TSR_FORCE_HOST=1;TSR_STAGE_KIB=64;TSR_SIM_RACE=fatal")
    add_test(NAME ggml_tesseract_e2e_hosted_tmax8 COMMAND test-ggml-tesseract)
    set_tests_properties(ggml_tesseract_e2e_hosted_tmax8 PROPERTIES ENVIRONMENT
        "TSR_FORCE_HOST=1;TSR_STAGE_KIB=64;TSR_SIM_TMAX=8;TSR_SIM_RACE=fatal")
    # The same on the mock kdev (the protocol layer with the ap_ctrl_none adapter model and DMA rules
    # that force bounce / read-modify-write transfers). These two live here, not in sw/transport,
    # as they test the backend end to end.
    add_test(NAME transport_ggml_e2e_mock COMMAND test-ggml-tesseract)
    set_tests_properties(transport_ggml_e2e_mock PROPERTIES
        ENVIRONMENT "TSR_DEVICE=mock;TSR_MOCK_DMA_ALIGN=64;TSR_MOCK_DMA_CHUNK_KIB=64;TSR_SIM_RACE=fatal")
    add_test(NAME transport_ggml_e2e_mock_tmax8 COMMAND test-ggml-tesseract)
    set_tests_properties(transport_ggml_e2e_mock_tmax8 PROPERTIES ENVIRONMENT
        "TSR_DEVICE=mock;TSR_MOCK_TMAX=8;TSR_MOCK_NUM_CH=3;TSR_MOCK_DMA_ALIGN=4096;TSR_MOCK_DMA_CHUNK_KIB=12;TSR_SIM_RACE=fatal")
    # MoE (SW-60 to SW-65): build_moe_ffn's graph with Gemma 4's router, the expert tensors placed per channel with the
    # expert stride, T = 1 .. 70, against the CPU. Three device configurations: every kind (the routing group is one
    # MOE_ROUTE record, the per-expert scale (src[3]) in the MUL_MAT_ID record), M6's kinds plus MUL_MAT_ID (the CPU selects the experts,
    # the device runs the matrix products) and every kind but MOE_ROUTE.
    add_executable(test-tsr-moe tests/test-tsr-moe.cpp)
    target_link_libraries(test-tsr-moe PRIVATE ggml ggml-base)
    target_compile_features(test-tsr-moe PRIVATE cxx_std_17)
    target_compile_options(test-tsr-moe PRIVATE ${TSR_FP_FLAGS} -Wall -Wextra)
    set_target_properties(test-tsr-moe PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME ggml_tesseract_moe COMMAND test-tsr-moe)
    set_tests_properties(ggml_tesseract_moe PROPERTIES ENVIRONMENT "TSR_SIM_RACE=fatal;TSR_TEST_ROUTE=1;TSR_TEST_MMID=1")
    add_test(NAME ggml_tesseract_moe_tmax8 COMMAND test-tsr-moe)
    set_tests_properties(ggml_tesseract_moe_tmax8 PROPERTIES ENVIRONMENT
        "TSR_SIM_TMAX=8;TSR_SIM_RACE=fatal;TSR_TEST_ROUTE=1;TSR_TEST_MMID=1")
    add_test(NAME ggml_tesseract_moe_m6 COMMAND test-tsr-moe)
    set_tests_properties(ggml_tesseract_moe_m6 PROPERTIES ENVIRONMENT
        "TSR_KINDS=m6,+MUL_MAT_ID;TSR_SIM_RACE=fatal;TSR_TEST_ROUTE=0;TSR_TEST_MMID=1")
    add_test(NAME ggml_tesseract_moe_host_route COMMAND test-tsr-moe)
    set_tests_properties(ggml_tesseract_moe_host_route PROPERTIES ENVIRONMENT
        "TSR_KINDS=all,-MOE_ROUTE;TSR_SIM_RACE=fatal;TSR_TEST_ROUTE=0;TSR_TEST_MMID=1")

    # these e2e cases are M6's (MUL_MAT only: "ADD must be rejected"; the IO region
    # filled to force host memory and the staged path): they run with the device restricted to M6's
    # kinds (TSR_KINDS=m6, SW-14) and IO-only compute windows (TSR_COMPUTE_WINDOWS=io). M7 is
    # covered by ggml_tesseract_units, _opl_launch, _attn and the tiny-model graph tests.
    foreach (_tsr_t ggml_tesseract_e2e ggml_tesseract_e2e_tmax8 ggml_tesseract_e2e_hosted ggml_tesseract_e2e_hosted_tmax8
                    transport_ggml_e2e_mock transport_ggml_e2e_mock_tmax8)
        set_property(TEST ${_tsr_t} APPEND PROPERTY ENVIRONMENT "TSR_KINDS=m6" "TSR_COMPUTE_WINDOWS=io")
    endforeach()

    # The single-output MUL_MAT case of test-backend-ops (f32 x f32, m=1 n=1 k=2048), checked
    # bit-exactly against the spec model; see the header of the source for why.
    add_executable(test-tsr-scalar-nmse tests/test-tsr-scalar-nmse.cpp)
    target_include_directories(test-tsr-scalar-nmse PRIVATE
        ${TESSERACT_ROOT}/third_party/llama.cpp/ggml/src)          # ggml-quants.h
    target_link_libraries(test-tsr-scalar-nmse PRIVATE ggml ggml-base tsr_ref)
    target_compile_features(test-tsr-scalar-nmse PRIVATE cxx_std_17)
    target_compile_options(test-tsr-scalar-nmse PRIVATE ${TSR_FP_FLAGS} -Wall -Wextra)
    set_target_properties(test-tsr-scalar-nmse PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME ggml_tesseract_scalar_nmse COMMAND test-tsr-scalar-nmse)
    set_tests_properties(ggml_tesseract_scalar_nmse PROPERTIES ENVIRONMENT "TSR_SIM_RACE=fatal")

    # SW §6.9 versions: the description and the versions hook on tsr-fw.elf (full); a subset image
    # (fw_exec_ref: NOP, JOIN, MUL_MAT) and TSR_KINDS=m6 route MUL_MAT only, the ADD of two MUL_MAT
    # results runs on the CPU (subset, m6; on the device with the full image); an image older than this
    # backend's Tesseract Basis (fw_basis_old, 0.0.5) is not opened (old). The expected numbers are
    # derived from tsr/version.h, tsr_tables.h and tsr/opl.hpp.
    add_executable(test-tsr-versions tests/test-tsr-versions.cpp)
    target_link_libraries(test-tsr-versions PRIVATE ggml ggml-base ggml-cpu)
    target_include_directories(test-tsr-versions PRIVATE ${TESSERACT_ROOT}/sw/transport ${TESSERACT_ROOT}/sw/sim/include
                               ${TESSERACT_ROOT}/sw/ctrl/include)
    target_compile_features(test-tsr-versions PRIVATE cxx_std_17)
    target_compile_options(test-tsr-versions PRIVATE -Wall -Wextra)
    set_target_properties(test-tsr-versions PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME ggml_tesseract_versions_full COMMAND test-tsr-versions full)
    add_test(NAME ggml_tesseract_versions_no_local_scale COMMAND test-tsr-versions full)
    set_tests_properties(ggml_tesseract_versions_no_local_scale PROPERTIES ENVIRONMENT
                         "TSR_DEVICE=sim;TSR_SIM_MVM_LOCAL_SCALE=0;TSR_SIM_RACE=fatal")
    add_test(NAME ggml_tesseract_versions_no_local_softcap COMMAND test-tsr-versions full)
    set_tests_properties(ggml_tesseract_versions_no_local_softcap PROPERTIES ENVIRONMENT
                         "TSR_DEVICE=sim;TSR_SIM_MVM_LOCAL_SOFTCAP=0;TSR_SIM_RACE=fatal")
    add_test(NAME ggml_tesseract_versions_subset COMMAND test-tsr-versions subset ${TSR_FW_TEST_ELF_fw_exec_ref})
    add_test(NAME ggml_tesseract_versions_m6 COMMAND test-tsr-versions m6)
    add_test(NAME ggml_tesseract_versions_old COMMAND test-tsr-versions old ${TSR_FW_TEST_ELF_fw_basis_old})
    set_tests_properties(ggml_tesseract_versions_full ggml_tesseract_versions_subset ggml_tesseract_versions_m6
                         ggml_tesseract_versions_old PROPERTIES TIMEOUT 120 ENVIRONMENT "TSR_SIM_RACE=fatal")

    # SW §10.2 ggml_tesseract_attn: KV buffers (planes, conversion, state save / load), mask
    # summaries and f32 copies, and SET_ROWS + FLASH_ATTN_EXT on the device against the CPU backend
    # (NMSE) and tsr_ref_fa (bit for bit), D 64 / 128 / 256, GQA, decode and prefill, causal / SWA /
    # wrapped ring / GENERAL masks; _tmax8: T_MAX 8 (query tiles of several tokens, head subsets).
    add_executable(test-tsr-attn tests/test-tsr-attn.cpp)
    target_include_directories(test-tsr-attn PRIVATE
        ${TESSERACT_ROOT}/third_party/llama.cpp/ggml/src)          # ggml-quants.h (quantize_row_q8_0_ref)
    target_link_libraries(test-tsr-attn PRIVATE ggml ggml-base ggml-cpu tsr_ref)
    target_compile_features(test-tsr-attn PRIVATE cxx_std_17)
    target_compile_options(test-tsr-attn PRIVATE ${TSR_FP_FLAGS} -Wall -Wextra)
    set_target_properties(test-tsr-attn PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME ggml_tesseract_attn COMMAND test-tsr-attn)
    set_tests_properties(ggml_tesseract_attn PROPERTIES ENVIRONMENT "TSR_SIM_RACE=fatal")
    add_test(NAME ggml_tesseract_attn_tmax8 COMMAND test-tsr-attn)
    set_tests_properties(ggml_tesseract_attn_tmax8 PROPERTIES ENVIRONMENT "TSR_SIM_TMAX=8;TSR_SIM_RACE=fatal")
    # every record in its own op list, so FA_NEW crosses a cut (SW-43)
    add_test(NAME ggml_tesseract_attn_tmax4 COMMAND test-tsr-attn)
    set_tests_properties(ggml_tesseract_attn_tmax4 PROPERTIES ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_TMAX=4;TSR_SIM_RACE=fatal")
    add_test(NAME ggml_tesseract_attn_split1 COMMAND test-tsr-attn)
    set_tests_properties(ggml_tesseract_attn_split1 PROPERTIES ENVIRONMENT "TSR_OPL_SPLIT=1;TSR_SIM_RACE=fatal")

    # SW-117 to SW-120 (tests/test-tsr-qwen4.cpp): the pieces of qwen4exp's graph that the device takes, against the CPU backend:
    # REPEAT [n, 1, T] -> [n, hc, T] and the raw grouped-norm gamma; the PLE convolution (IM2COL + MUL_MAT + CONT + SILU and the state
    # store, one SSM_CONV record of d_conv 10) over several steps with F32 and BF16 weights, and with the result written through the
    # device scratch (TSR_PLE_CONV_HOP=1). T_MAX 4 is the card image's.
    add_executable(test-tsr-qwen4 tests/test-tsr-qwen4.cpp)
    target_link_libraries(test-tsr-qwen4 PRIVATE ggml ggml-base ggml-cpu)
    target_compile_features(test-tsr-qwen4 PRIVATE cxx_std_17)
    target_compile_options(test-tsr-qwen4 PRIVATE ${TSR_FP_FLAGS} -Wall -Wextra)
    set_target_properties(test-tsr-qwen4 PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME ggml_tesseract_qwen4_repeat COMMAND test-tsr-qwen4 repeat)
    set_tests_properties(ggml_tesseract_qwen4_repeat PROPERTIES ENVIRONMENT "TSR_SIM_RACE=fatal")
    add_test(NAME ggml_tesseract_qwen4_conv COMMAND test-tsr-qwen4 conv)
    set_tests_properties(ggml_tesseract_qwen4_conv PROPERTIES TIMEOUT 600 ENVIRONMENT "TSR_SIM_RACE=fatal")
    # SW-130: the merged qkvz weight of a Gated DeltaNet layer, stored in two blocks of rows (the debug log says so; the default and TSR_QKVZ_SPLIT=2),
    # is read back as the bytes that went in, and so is the whole weight with TSR_QKVZ_SPLIT=0
    # (the z block of the test is small: TSR_QKVZ_SPLIT_MIN_KIB=0 splits it; by default a small z block stays whole)
    add_test(NAME ggml_tesseract_qwen4_qkvz
             COMMAND sh -c "TSR_DEBUG=1 $<TARGET_FILE:test-tsr-qwen4> qkvz > qkvz.log 2>&1; rc=$?; cat qkvz.log; test $rc -eq 0 && grep -q 'in blocks of 512 and 256 rows' qkvz.log")
    set_tests_properties(ggml_tesseract_qwen4_qkvz PROPERTIES TIMEOUT 600 ENVIRONMENT "TSR_QKVZ_SPLIT_MIN_KIB=0;TSR_SIM_RACE=fatal")
    add_test(NAME ggml_tesseract_qwen4_qkvz_whole COMMAND test-tsr-qwen4 qkvz)
    set_tests_properties(ggml_tesseract_qwen4_qkvz_whole PROPERTIES TIMEOUT 600 ENVIRONMENT "TSR_QKVZ_SPLIT=0;TSR_QKVZ_SPLIT_MIN_KIB=0;TSR_SIM_RACE=fatal")
    add_test(NAME ggml_tesseract_qwen4_qkvz_small
             COMMAND sh -c "TSR_DEBUG=1 $<TARGET_FILE:test-tsr-qwen4> qkvz > qkvz_small.log 2>&1; rc=$?; cat qkvz_small.log; test $rc -eq 0 && ! grep -q 'in blocks of' qkvz_small.log")
    set_tests_properties(ggml_tesseract_qwen4_qkvz_small PROPERTIES TIMEOUT 600 ENVIRONMENT "TSR_SIM_RACE=fatal")
    add_test(NAME ggml_tesseract_qwen4_ple COMMAND test-tsr-qwen4 ple)
    set_tests_properties(ggml_tesseract_qwen4_ple PROPERTIES TIMEOUT 600 ENVIRONMENT "TSR_SIM_RACE=fatal")
    add_test(NAME ggml_tesseract_qwen4_ple_tmax4 COMMAND test-tsr-qwen4 ple)
    set_tests_properties(ggml_tesseract_qwen4_ple_tmax4 PROPERTIES TIMEOUT 600 ENVIRONMENT "TSR_SIM_TMAX=4;TSR_SIM_RACE=fatal")

    # test-backend-ops: Tesseract0 vs the CPU backend (spec "Verification strategy", op level), every MUL_MAT
    # case, tolerances untouched. One case is left out here and covered by
    # ggml_tesseract_scalar_nmse instead: MUL_MAT(type_a=f32,type_b=f32,m=1,n=1,k=2048) has a
    # single output element, so its NMSE is the squared relative error of one dot product of
    # fresh random data; with the spec's 8-bit weights and activations it exceeds 5e-4 in ~15%
    # of runs on a correct device (measured: 299/2000 trials, the same count as an exact dot
    # product of the 8-bit operands). The full, unfiltered command is in README.md.
    # the case MUL_MAT(type_a=f16,type_b=f32,m=16,n=2105344,k=32) (2.1 M tokens, staged in
    # 16 launches of 131,072 single-token tiles at the sim's T_MAX 1: 8.4 M tile ops through the
    # interpreted firmware, ~50 s, and over 15 min with the race detector) runs in its own ctest
    # labeled slow, without the race detector; the two ctests together run the whole case set.
    if (TARGET test-backend-ops)
        add_test(NAME ggml_tesseract_backend_ops
                 COMMAND test-backend-ops test -o MUL_MAT -b Tesseract0
                         -p "^(?!type_a=f32,type_b=f32,m=1,n=1,k=2048,|type_a=f16,type_b=f32,m=16,n=2105344,k=32,)")
        set_tests_properties(ggml_tesseract_backend_ops PROPERTIES ENVIRONMENT "TSR_SIM_RACE=fatal")
        add_test(NAME ggml_tesseract_backend_ops_bigt
                 COMMAND test-backend-ops test -o MUL_MAT -b Tesseract0 -p "^type_a=f16,type_b=f32,m=16,n=2105344,k=32,")
        set_tests_properties(ggml_tesseract_backend_ops_bigt PROPERTIES LABELS slow ENVIRONMENT "TSR_SIM_RACE=off")
        # MoE (SW-62): the MUL_MAT_ID cases of llama.cpp: those the device runs are compared with the CPU, the others are
        # refused. Two groups of cases that llama.cpp b13085 added are left out, both open limits (docs/llama-pin.md):
        # the case n=65536 of Q8_0, whose x lives in host memory (a MUL_MAT stages such an x, a MUL_MAT_ID does not; the
        # token count is not known to supports_op, and the weight probe uses 512, so a refusal at run time would make the CPU
        # read the experts back from the device), and the cases with skip=1 or more (id -1 slots, the moe_cache form: the
        # lowering reads every slot). The set has 1514 cases: 1 with n=65536, 402 with skip, and the 1111 of the ctest
        # (864 run on the device and compared with the CPU, 247 refused: m not a multiple of 16, k not a multiple of the
        # block, iq2_xxs).
        add_test(NAME ggml_tesseract_backend_ops_mul_mat_id
                 COMMAND test-backend-ops test -o MUL_MAT_ID -b Tesseract0
                         -p "^(?!.*,n=65536,)(?!.*,skip=[1-9])")
        set_tests_properties(ggml_tesseract_backend_ops_mul_mat_id PROPERTIES TIMEOUT 1200 ENVIRONMENT "TSR_SIM_RACE=fatal")
    endif()
endif()

# llama.cpp's own tests that load models with default offload settings (no --no-kv-offload):
# with the Tesseract device registered (GPU type) llama.cpp puts the KV cache in a Tesseract
# buffer, and M6 runs no KV ops (SET_ROWS, attention), so the scheduler aborts — the documented
# M6 constraint (spec "lowering constraints", docs/llama-pin.md: run llama.cpp with -nkvo). These
# tests check llama.cpp itself, so they run with TSR_DEVICE=none (no Tesseract device).
if (CMAKE_VERSION VERSION_GREATER_EQUAL 3.28)
    foreach (t test-llama-context test-llama-context-model test-thread-safety
             test-speculative-rejection-sampling test-backend-sched test-mtmd-model)
        get_property(_tsr_has_test DIRECTORY ${TESSERACT_ROOT}/third_party/llama.cpp/tests PROPERTY TESTS)
        if (t IN_LIST _tsr_has_test)
            set_property(TEST ${t} DIRECTORY ${TESSERACT_ROOT}/third_party/llama.cpp/tests
                         APPEND PROPERTY ENVIRONMENT "TSR_DEVICE=none")
        endif()
    endforeach()
    # test-backend-sched and test-mtmd-model run on every device they find, including this one, and test-backend-sched
    # builds scheduler graphs of plain ADDs on it. test-speculative-rejection-sampling loads a generated model with the
    # default offload. All three check llama.cpp, not the device.
    # test-conversion-fp8 and test-kv-cache-scales are unittest modules that run `python3` and need torch, safetensors
    # and (the second) transformers, which the python3 on PATH has not: off here. With a Python that has them:
    #   (cd third_party/llama.cpp && $TSR_TORCH_PYTHON -B -m unittest discover -s tests -p test_conversion_fp8.py)
    # test-quant-type-selection fetches GGUF headers over HTTP into ~/.cache/llama.cpp/gguf-headers and compares them
    # with a snapshot: it needs the network, and a cache entry older than the snapshot fails it (with or without the
    # device). Off, like test-tokenizers-ggml-vocabs below.
    foreach (t test-conversion-fp8 test-kv-cache-scales test-quant-type-selection)
        get_property(_tsr_has_test DIRECTORY ${TESSERACT_ROOT}/third_party/llama.cpp/tests PROPERTY TESTS)
        if (t IN_LIST _tsr_has_test)
            set_property(TEST ${t} DIRECTORY ${TESSERACT_ROOT}/third_party/llama.cpp/tests PROPERTY DISABLED ON)
        endif()
    endforeach()
    # test-tokenizers-ggml-vocabs (tests/test-tokenizers-repo.sh) runs `git clone` / `git pull` of
    # https://huggingface.co/ggml-org/vocabs into third_party/llama.cpp/models/ggml-vocabs: network
    # access and writes inside the pinned llama.cpp tree from `ctest`, and a failure whenever the
    # remote changes or is unreachable. It tests llama.cpp's tokenizers only: disabled here.
    get_property(_tsr_has_test DIRECTORY ${TESSERACT_ROOT}/third_party/llama.cpp/tests PROPERTY TESTS)
    if (test-tokenizers-ggml-vocabs IN_LIST _tsr_has_test)
        set_property(TEST test-tokenizers-ggml-vocabs DIRECTORY ${TESSERACT_ROOT}/third_party/llama.cpp/tests
                     PROPERTY DISABLED ON)
    endif()
endif()

# Tiny-model graph tests (ggml_tesseract_graph_*_tiny) and the M7 test-backend-ops
# coverage (ggml_tesseract_backend_ops_<op>); the generator, the drivers and the rationale are in tests/.
include(${CMAKE_CURRENT_SOURCE_DIR}/tests/tiny.cmake)

# llama.cpp's state save / load with the KV cache in device KV planes (SW §9.3 "KV buffers",
# AT §4.6) on the tiny Qwen2 model: device -> device bit-identical logits, device -> CPU state bytes,
# sequence state into a cleared context (tests/test-tsr-kvstate.cpp).
if (TARGET llama AND TARGET tsr_tiny_models AND TARGET ggml-tesseract)
    add_executable(test-tsr-kvstate tests/test-tsr-kvstate.cpp)
    target_link_libraries(test-tsr-kvstate PRIVATE llama ggml)
    target_compile_features(test-tsr-kvstate PRIVATE cxx_std_17)
    target_compile_options(test-tsr-kvstate PRIVATE -Wall -Wextra)
    set_target_properties(test-tsr-kvstate PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME ggml_tesseract_kvstate COMMAND test-tsr-kvstate ${TSR_TINY_MODEL_DIR}/qwen2-tiny-q8_0.gguf)
    set_tests_properties(ggml_tesseract_kvstate PROPERTIES TIMEOUT 300
        ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;LLAMA_ATTN_ROT_DISABLE=1")
endif()

# Qwen4's indexer on the device through llama.cpp's own API (tests/test-tsr-qwen4-indexer.cpp, SW-124 to SW-126, AT-23): a state saved on the device
# and loaded into another device context; contexts of 4,096, 32,768 and 131,072 cells (the probe and the reserve plan on the device, "fused top-k mask
# enabled"); two and five sequences against the CPU; and the indexer cache on the host when TSR_KINDS has no QSA_SCORE (the run goes through).
if (TARGET llama AND TARGET tsr_tiny_models AND TARGET ggml-tesseract)
    add_executable(test-tsr-qwen4-indexer tests/test-tsr-qwen4-indexer.cpp)
    target_link_libraries(test-tsr-qwen4-indexer PRIVATE llama ggml)
    target_compile_features(test-tsr-qwen4-indexer PRIVATE cxx_std_17)
    target_compile_options(test-tsr-qwen4-indexer PRIVATE -Wall -Wextra)
    set_target_properties(test-tsr-qwen4-indexer PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    foreach (_c "state|state|TSR_SIM_TMAX=1" "state_tmax4|state|TSR_SIM_TMAX=4"
                "ctx_4096|ctx 4096 1 80|TSR_SIM_TMAX=1" "ctx_32768|ctx 32768 1 80|TSR_SIM_TMAX=1" "ctx_131072|ctx 131072 1 40|TSR_SIM_TMAX=1"
                "np2|ctx 4096 2 60|TSR_SIM_TMAX=4" "np5|ctx 4096 5 60|TSR_SIM_TMAX=8" "np5_tmax1|ctx 4096 5 60|TSR_SIM_TMAX=1"
                "no_qsa|ctx 4096 1 80|TSR_SIM_TMAX=1@TSR_KINDS=all,-QSA_SCORE"
                # llama.cpp's attention rotation on (the default with a q8_0 cache): the indexer cache stays on the host, the run goes through
                "rot_default|ctx 4096 1 80|TSR_SIM_TMAX=1@LLAMA_ATTN_ROT_DISABLE=0")
        string(REPLACE "|" ";" _f "${_c}")
        list(GET _f 0 _n)
        list(GET _f 1 _args)
        list(GET _f 2 _env)
        string(REPLACE "@" ";" _env "${_env}")
        separate_arguments(_args)
        add_test(NAME ggml_tesseract_qwen4_indexer_${_n} COMMAND test-tsr-qwen4-indexer ${TSR_TINY_MODEL_DIR}/qwen4-tiny-q8_0.gguf ${_args})
        set_tests_properties(ggml_tesseract_qwen4_indexer_${_n} PROPERTIES TIMEOUT 900
            ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;LLAMA_ATTN_ROT_DISABLE=1;${_env}")
    endforeach()
    # The device logits against those with the indexer on the CPU, bit for bit (TSR_KINDS=all,-QSA_SCORE,-QSA_SELECT: the cache lives on the host and the
    # CPU selects with the inputs the device made): the rows of several sequences whose pools are not one run of consecutive cells (the general rows of
    # QSA_SELECT, np2 and np5), and a ubatch of more tokens than a QSA_SCORE record takes (the pool-only stores in several records: chunks of 64 and of 8 tokens with
    # TSR_TEST_QSA_CHUNK, and the real ubatch of 2,048 tokens against the chunk of 2,000, a slow test).
    # The CPU-only comparison of those runs is a sanity bound: the selection flips between the two numerics.
    foreach (_c "np2_hostsel|4096 2 60|TSR_SIM_TMAX=4" "np5_hostsel|4096 5 60|TSR_SIM_TMAX=8" "chunk64|4096 1 300 256|TSR_SIM_TMAX=1@TSR_TEST_QSA_CHUNK=64"
                "chunk8_tmax4|4096 1 120 64|TSR_SIM_TMAX=4@TSR_TEST_QSA_CHUNK=8" "ub2048|4096 1 2100 2048|TSR_SIM_TMAX=1")
        string(REPLACE "|" ";" _f "${_c}")
        list(GET _f 0 _n)
        list(GET _f 1 _args)
        list(GET _f 2 _env)
        string(REPLACE "@" ";" _env "${_env}")
        add_test(NAME ggml_tesseract_qwen4_indexer_${_n}
                 COMMAND sh -c "rm -f \"$0\" && TSR_TEST_DUMP=\"$0\" \"$1\" \"$2\" ctx $3 && \
                               TSR_KINDS=all,-QSA_SCORE,-QSA_SELECT TSR_TEST_COMPARE=\"$0\" \"$1\" \"$2\" ctx $3"
                         ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/qwen4_indexer_${_n}.logits $<TARGET_FILE:test-tsr-qwen4-indexer>
                         ${TSR_TINY_MODEL_DIR}/qwen4-tiny-q8_0.gguf "${_args}")
        set_tests_properties(ggml_tesseract_qwen4_indexer_${_n} PROPERTIES TIMEOUT 1800
            ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;LLAMA_ATTN_ROT_DISABLE=1;${_env}")
        if (_n STREQUAL "ub2048")           # 4 minutes alone: the chunk tests above take the same path with a short ubatch
            set_tests_properties(ggml_tesseract_qwen4_indexer_${_n} PROPERTIES LABELS slow)
        endif()
    endforeach()
endif()

# Gated DeltaNet logits, device against CPU, short prompts and single-token steps, the tiny Qwen3.5-style models
# (tests/test-tsr-gdn-logits.cpp, SW §7.10). The second model has the real models' S_v = 128.
if (TARGET llama AND TARGET tsr_tiny_models AND TARGET ggml-tesseract)
    add_executable(test-tsr-gdn-logits tests/test-tsr-gdn-logits.cpp)
    target_link_libraries(test-tsr-gdn-logits PRIVATE llama ggml)
    target_compile_features(test-tsr-gdn-logits PRIVATE cxx_std_17)
    target_compile_options(test-tsr-gdn-logits PRIVATE -Wall -Wextra)
    target_include_directories(test-tsr-gdn-logits PRIVATE ${TESSERACT_ROOT}/third_party/llama.cpp/ggml/include)
    set_target_properties(test-tsr-gdn-logits PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    foreach (_m qwen35-tiny-q8_0 qwen35-tiny-s128-q8_0)
        add_test(NAME ggml_tesseract_gdn_logits_${_m} COMMAND test-tsr-gdn-logits ${TSR_TINY_MODEL_DIR}/${_m}.gguf 3)
        set_tests_properties(ggml_tesseract_gdn_logits_${_m} PROPERTIES TIMEOUT 300
            ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;LLAMA_ATTN_ROT_DISABLE=1")
    endforeach()
endif()

# FILL on the device (SW-109): the clearing of a recurrent-state cell that llama.cpp's build_rs does with an in-place FILL. A cell
# holding NaN is cleared by the start of a new sequence (tests/test-tsr-fill-cell.cpp, poison), and two sequences with a restart on a
# used cell agree with the CPU and with a fresh context (two). The second model has the real models' S_v = 128.
if (TARGET llama AND TARGET tsr_tiny_models AND TARGET ggml-tesseract)
    add_executable(test-tsr-fill-cell tests/test-tsr-fill-cell.cpp)
    target_link_libraries(test-tsr-fill-cell PRIVATE llama ggml)
    target_compile_features(test-tsr-fill-cell PRIVATE cxx_std_17)
    target_compile_options(test-tsr-fill-cell PRIVATE -Wall -Wextra)
    target_include_directories(test-tsr-fill-cell PRIVATE ${TESSERACT_ROOT}/third_party/llama.cpp/ggml/include)
    set_target_properties(test-tsr-fill-cell PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    foreach (_m qwen35-tiny-q8_0 qwen35-tiny-s128-q8_0)
        foreach (_mode poison two)
            add_test(NAME ggml_tesseract_fill_cell_${_mode}_${_m} COMMAND test-tsr-fill-cell ${TSR_TINY_MODEL_DIR}/${_m}.gguf ${_mode})
            set_tests_properties(ggml_tesseract_fill_cell_${_mode}_${_m} PROPERTIES TIMEOUT 600
                ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;LLAMA_ATTN_ROT_DISABLE=1")
        endforeach()
    endforeach()
endif()

# The verification batch of multi-token prediction (tests/test-tsr-mtp.cpp, SW §7.11, SW-83, SW-112): a context with n_rs_seq = K
# (llama.cpp's rs_replay) decodes batches of up to K + 1 tokens with every row's logits and rolls the rejected tail back; the next
# decode replays the pending tokens that were kept. The rows are compared with plain
# decoding on the same device and with the CPU. The models are the tiny Qwen3.5-style ones (S_v 32: the composed Gated DeltaNet
# path, S_v 128: the fused path on the simulator's CAPS); the second run is the card configuration (T_MAX 4, no GDN op).
if (TARGET llama AND TARGET tsr_tiny_models AND TARGET ggml-tesseract)
    add_executable(test-tsr-mtp tests/test-tsr-mtp.cpp)
    target_link_libraries(test-tsr-mtp PRIVATE llama ggml)
    target_compile_features(test-tsr-mtp PRIVATE cxx_std_17)
    target_compile_options(test-tsr-mtp PRIVATE -Wall -Wextra)
    target_include_directories(test-tsr-mtp PRIVATE ${TESSERACT_ROOT}/third_party/llama.cpp/ggml/include)
    set_target_properties(test-tsr-mtp PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    foreach (_m qwen35-tiny-mtp-q8_0 qwen35-tiny-s128-mtp-q8_0)
        add_test(NAME ggml_tesseract_mtp_${_m} COMMAND test-tsr-mtp ${TSR_TINY_MODEL_DIR}/${_m}.gguf 3 12)
        set_tests_properties(ggml_tesseract_mtp_${_m} PROPERTIES TIMEOUT 600
            ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;TSR_SIM_TMAX=4;LLAMA_ATTN_ROT_DISABLE=1")
        # K = 1, the documented setting (the pending tokens are the last two)
        add_test(NAME ggml_tesseract_mtp_k1_${_m} COMMAND test-tsr-mtp ${TSR_TINY_MODEL_DIR}/${_m}.gguf 1 14)
        set_tests_properties(ggml_tesseract_mtp_k1_${_m} PROPERTIES TIMEOUT 600
            ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;TSR_SIM_TMAX=4;LLAMA_ATTN_ROT_DISABLE=1")
        # without the state group (SW-82, TSR_GDN_CELL=0): the replay records work on the node's state rows and generic CPY records move them
        add_test(NAME ggml_tesseract_mtp_nocell_${_m} COMMAND test-tsr-mtp ${TSR_TINY_MODEL_DIR}/${_m}.gguf 3 8)
        set_tests_properties(ggml_tesseract_mtp_nocell_${_m} PROPERTIES TIMEOUT 600
            ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;TSR_SIM_TMAX=4;TSR_GDN_CELL=0;LLAMA_ATTN_ROT_DISABLE=1")
        # without the snapshot slots (SW-115, TSR_GDN_SNAP=0): every step with pending tokens runs record A of SW-112
        add_test(NAME ggml_tesseract_mtp_nosnap_${_m} COMMAND test-tsr-mtp ${TSR_TINY_MODEL_DIR}/${_m}.gguf 3 12)
        set_tests_properties(ggml_tesseract_mtp_nosnap_${_m} PROPERTIES TIMEOUT 600
            ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;TSR_SIM_TMAX=4;TSR_GDN_SNAP=0;LLAMA_ATTN_ROT_DISABLE=1")
        # the snapshot area runs out (TSR_TEST_SNAP_CAP_KIB, SW-115): from the first launch, and in the middle of a run (the argument late);
        # the backend turns the slots off with one warning and the rows stay those of plain decoding (snapgrow: the cap lets the window double, the slots stay on)
        add_test(NAME ggml_tesseract_mtp_snapcap_${_m} COMMAND test-tsr-mtp ${TSR_TINY_MODEL_DIR}/${_m}.gguf 3 12)
        set_tests_properties(ggml_tesseract_mtp_snapcap_${_m} PROPERTIES TIMEOUT 600
            ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;TSR_SIM_TMAX=4;TSR_TEST_SNAP_CAP_KIB=1;LLAMA_ATTN_ROT_DISABLE=1")
        add_test(NAME ggml_tesseract_mtp_snapcap_late_${_m} COMMAND test-tsr-mtp ${TSR_TINY_MODEL_DIR}/${_m}.gguf 3 8 late)
        set_tests_properties(ggml_tesseract_mtp_snapcap_late_${_m} PROPERTIES TIMEOUT 600
            ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;TSR_SIM_TMAX=4;LLAMA_ATTN_ROT_DISABLE=1")
        add_test(NAME ggml_tesseract_mtp_snapgrow_${_m} COMMAND test-tsr-mtp ${TSR_TINY_MODEL_DIR}/${_m}.gguf 3 8 grow)
        set_tests_properties(ggml_tesseract_mtp_snapgrow_${_m} PROPERTIES TIMEOUT 600
            ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;TSR_SIM_TMAX=4;LLAMA_ATTN_ROT_DISABLE=1")
        add_test(NAME ggml_tesseract_mtp_card_${_m} COMMAND test-tsr-mtp ${TSR_TINY_MODEL_DIR}/${_m}.gguf 2 9)
        set_tests_properties(ggml_tesseract_mtp_card_${_m} PROPERTIES TIMEOUT 600
            ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;TSR_SIM_CARD=k4full;LLAMA_ATTN_ROT_DISABLE=1")
    endforeach()
    # a target without recurrent layers (tiny Gemma 4): nothing to replay, the rejected tail is a KV removal; tsr-mtp accepts n_rs_seq 0
    add_test(NAME ggml_tesseract_mtp_gemma4-tiny-q8_0 COMMAND test-tsr-mtp ${TSR_TINY_MODEL_DIR}/gemma4-tiny-q8_0.gguf 3 12)
    set_tests_properties(ggml_tesseract_mtp_gemma4-tiny-q8_0 PROPERTIES TIMEOUT 600
        ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;TSR_SIM_TMAX=4;LLAMA_ATTN_ROT_DISABLE=1")
    add_test(NAME ggml_tesseract_mtp_card_gemma4-tiny-q8_0 COMMAND test-tsr-mtp ${TSR_TINY_MODEL_DIR}/gemma4-tiny-q8_0.gguf 2 9)
    set_tests_properties(ggml_tesseract_mtp_card_gemma4-tiny-q8_0 PROPERTIES TIMEOUT 600
        ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;TSR_SIM_CARD=k4full;LLAMA_ATTN_ROT_DISABLE=1")
endif()

# A DFlash2 drafter next to its target with llama.cpp's default settings (tests/test-tsr-dflash.cpp, SW §7.11, SW-145): the layer inputs of the
# target go to the drafter through host copies when the backend cannot write the device buffer (the device) and through the buffer when it
# can (the CPU backend); the drafts and the generated tokens are those of LLAMA_DFLASH_DEV=0 either way. The pair is qwen3moe-tiny and
# its drafter (gen_tiny_models.py).
if (TARGET llama AND TARGET llama-common AND TARGET tsr_tiny_models AND TARGET ggml-tesseract)
    add_executable(test-tsr-dflash tests/test-tsr-dflash.cpp)
    target_link_libraries(test-tsr-dflash PRIVATE llama-common llama ggml)
    target_compile_features(test-tsr-dflash PRIVATE cxx_std_17)
    target_compile_options(test-tsr-dflash PRIVATE -Wall -Wextra)
    set_target_properties(test-tsr-dflash PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_test(NAME ggml_tesseract_dflash_dev_sim
             COMMAND test-tsr-dflash ${TSR_TINY_MODEL_DIR}/qwen3moe-tiny-q8_0.gguf ${TSR_TINY_MODEL_DIR}/dflash2-tiny-q8_0.gguf host)
    set_tests_properties(ggml_tesseract_dflash_dev_sim PROPERTIES TIMEOUT 600
        ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;LLAMA_ATTN_ROT_DISABLE=1")
    add_test(NAME ggml_tesseract_dflash_dev_cpu
             COMMAND test-tsr-dflash ${TSR_TINY_MODEL_DIR}/qwen3moe-tiny-q8_0.gguf ${TSR_TINY_MODEL_DIR}/dflash2-tiny-q8_0.gguf dev)
    set_tests_properties(ggml_tesseract_dflash_dev_cpu PROPERTIES TIMEOUT 600
        ENVIRONMENT "TSR_DEVICE=none;LLAMA_ATTN_ROT_DISABLE=1")
endif()
