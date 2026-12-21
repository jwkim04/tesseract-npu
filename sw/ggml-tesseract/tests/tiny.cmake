# sw/ggml-tesseract/tests/tiny.cmake — M7 on the simulator (docs/design/06-software-verification.md
# §10.2, §10.4): the tiny-model graph tests and the test-backend-ops coverage of the M7 kinds.
# Included from ../CMakeLists.txt (after the llama.cpp targets exist).
#
# Tiny models (SW-21): gen_tiny_models.py (gguf-py from the pinned llama.cpp + numpy) writes, at
# build time, into ${TSR_TINY_MODEL_DIR}:
#   qwen2-tiny-q8_0.gguf, qwen2-tiny-q4_k.gguf (2 layers), gemma4-tiny-q8_0.gguf (4 layers, 3 SWA +
#   1 full), gemma4-tiny-moe-q8_0.gguf (the same layers with a dense FFN beside 16 experts), gemma4-tiny-shared-q8_0.gguf (4 layers whose last two share the KV of the first two, as Gemma 4
#   E4B does), qwen35-tiny-q8_0.gguf and qwen35-tiny-s128-q8_0.gguf (Qwen3.5 / 3.8 layout: 3 Gated DeltaNet
#   layers and 1 full attention layer; S_v 32 and 128), qwen35-tiny-mtp-q8_0.gguf and qwen35-tiny-s128-mtp-q8_0.gguf (the
#   same with the multi-token prediction block, SW-83), qwen3moe-tiny-q8_0.gguf and qwen3moe-tiny-q4_k.gguf
#   (Qwen3-30B-A3B's graph: 2 layers, 64 experts, 8 used), qwen4-tiny-q8_0.gguf, qwen4-tiny-wide-q8_0.gguf, qwen4-tiny-q4km.gguf and
#   qwen4-tiny-mtp-q8_0.gguf (Qwen4-35B-A3B's layout, llama.cpp "qwen4exp": 4 layers, 3 Gated DeltaNet + 1 sparse-attention (QSA) layer,
#   4 hyper-connection streams, a PLE module, 32 experts with a shared expert; the indexer keeps 16 cells (4 pools), in the wide
#   file 256 cells (64 pools); the q4km file has Q4_K_M's types; the last is the multi-token prediction sidecar), dflash2-tiny-q8_0.gguf (the
#   DFlash2 drafter of qwen3moe-tiny), tiny-prompts.txt — random weights, 64-row vocabularies, no binary in git. The Qwen4 files carry the
#   tensor names, shapes and metadata keys of the ggml-org GGUFs; qwen4_header_check.py compares a tiny file with a real one.
#
# Graph tests (m7_tests.py graph): klcheck generates with the M7 settings (--phase m7) on the device;
# the log must show exactly one Tesseract split in every single-token decode graph the scheduler
# splits (GGML_SCHED_DEBUG=2), exactly one launch per single-token decode (64 of them: 4 prompts x 16)
# and one launch per ubatch in prefill (-ub 16: prompts of 48-60 and 251-343 tokens, 3-22 ubatches;
# the long ones cross the 256-cell KV bucket in decode and in prefill and wrap Gemma 4's 256-cell SWA
# ring, gen_tiny_models.py PROMPTS); then the KL against the CPU backend with klcheck's criterion,
# mean KL <= max(--min-kl, 3 x floor) and top-1 >= --min-top1 (docs/klcheck.md "Pass"). The floor is
# the mean over the 1-ulp floor runs of the seeds 1 to 3 (m7_tests.py --floor-seeds, as klcheck all),
# and the device run takes no TSR_KINDS from the environment (the tests check the full kind set).
#
# The bounds (measurements, these prompts, 96 positions per model: 8 prompt-tail rows + 16
# generated rows of 4 prompts; deterministic, the same every run). The M6 ratios and the first M7
# ratio are against the floor of seed 1 alone; the second
# M7 ratio is against the mean floor of the seeds 1 to 3, which the tests use:
#   model        M6 mean KL (ratio, seed 1)  M7 mean KL (ratio seed 1 / mean)  floor seed 1 / mean  top-1
#   qwen2 q8_0   1.42e-4 (0.65)              1.03e-4 (0.47 / 0.60)             2.20e-4 / 1.71e-4    100 %
#   qwen2 q4_k   1.17e-4 (0.79)              1.47e-4 (0.99 / 1.47)             1.48e-4 / 1.00e-4    100 %
#   gemma4 q8_0  6.05e-4 (4.2)               6.89e-4 (4.8 / 1.69)              1.44e-4 / 4.07e-4    100 %
# The Qwen2 tests use klcheck's criterion as it is (3 x floor). Gemma 4 adds --min-kl 3e-3
# (openTPU's absolute MAX_KL form, docs/klcheck.md): the 1-ulp floor of a 4-layer random model
# underestimates its sensitivity, which M6 (the MUL_MATs on the device, bit-exact with the spec model
# by numcheck B1; attention on the CPU) already shows at ratio 4.2: the floor's nudge is absorbed by
# the first q8_0 activation quantization in most positions (24 of 96 floor rows bit-identical), the
# device's f32-level differences after every MUL_MAT flip q8_0 roundings of the KV cache and later
# activations. Injected errors, the CPU on the device's tokens with an edited GGUF: Gemma 4 sliding
# window 16 -> 15: mean KL 0.41, top-1 90.6 %; freq_base_swa x 1.001: 6.4e-3; RMS eps 1e-6 -> 1e-3:
# 8.1e-3; Qwen2 freq_base x 1.001: 4.2e-4; eps 1e-6 -> 1e-3: 4.4e-4. --min-top1 0.95 (the spec's
# 0.8 would pass the sliding-window error). Against the mean of three floors the Gemma 4 M7 ratio is
# 1.7 (0.79 to 4.8 per seed); --min-kl stays.
# The Qwen3 MoE models (SW-77; 96 positions, mean of three floors) have the same shape of result: the 1-ulp floor of a
# 2-layer random model with a router is small, the device's mean KL is 3.98e-4 (Q8_0, ratio 11.5, floor 3.5e-5) and
# 5.84e-4 (Q4_K, ratio 4.7, floor 1.2e-4), top-1 100 %. M6 on the Q8_0 model (the CPU selects the experts, the device
# runs the matrix products) gives 4.85e-4, so the routing on the device is not the larger part. --min-kl 1e-3
# (openTPU's MAX_KL form, docs/klcheck.md) is 2.5 times the Q8_0 value; a router or expert error of the size of a wrong
# expert gives mean KL above 1e-1.
#
# The Qwen3.5 S_v 128 model (--min-kl 5e-4): the CPU backend's logits for its two long prompts give a mean KL of 4.0e-4 against the
# device, and the floor of seeds 1 to 3 is 1.05e-4, so 3 x floor does not cover it. 5e-4 is 1.2 times that mean KL.
#
# The Qwen4 models on the device (ggml_tesseract_graph_qwen4_tiny, _wide, _q4km; SW-117 to SW-126): the hyper-connection mixers and combines,
# the PLE gate and the indexer of the sparse-attention layer are records of their own kinds, so a decode token is one launch and one device
# split. A prefill ubatch of more tokens than T_MAX has several splits: the score and the selection of the indexer run on the CPU (the stores
# and the pooling stay on the device), and so do the hyper-connection chains that break the 64-byte rule at T > 1 (--prefill any). The 1-ulp
# floors of klcheck feed embeddings, and an embedding row gives the PLE n-gram hash another input than the token does, so the floor measures
# that change and no device error (docs/klcheck.md): the tests take no floor (m7_tests.py graph --no-floor) and bound the mean KL absolutely
# (--min-kl, about 3 times the measurement). The bounds (96 positions, deterministic; the CPU's replay of the device's tokens):
#   model          mean KL   top-1    --min-kl --min-top1
#   qwen4 q8_0     9.3e-3   90.6 %   3e-2     0.85
#   qwen4 wide     4.6e-3   96.9 %   1e-2     0.90
#   qwen4 q4km     2.7e-2   92.7 %   8e-2     0.85
# The same models with the MUL_MATs alone on the device (--phase m6) have a mean KL of the same size: the matrix products of a random 4-layer model
# with a router, Q8_0 activations and the F32 router converted to Q8_0 are the error, not the records of the kinds.
# The `_tmax4` variants run T_MAX 4 with ubatches of 4 tokens: a prefill ubatch is then the full form of the indexer (several rows, several pools
# visible per row). The ggml_tesseract_qwen4_kind_* tests replay the generated tokens with one kind turned off (TSR_KINDS=all,-X): the logits equal
# the full-kind run bit for bit for HC_MIX, HC_POST and the narrow model's indexer, and to a mean KL of 1e-5 for PLE_GATE and of 1.5e-4 for the wide model's indexer.
# ggml_tesseract_qwen4_indexer_* (tests/test-tsr-qwen4-indexer.cpp) run llama.cpp's own API: a state saved on the device and loaded into another device context, contexts of 4,096,
# 32,768 and 131,072 cells, two and five sequences, and the indexer cache on the host without QSA_SCORE.
# The Qwen4 models also run on the CPU (m7_tests.py cpu-ubatch, ggml_tesseract_cpu_qwen4_tiny, _wide and _q4km): klcheck generates
# 4 prompts x 9 tokens in ubatches of 16 (the long prompts of 254 and 335 tokens are 16 and 21 chunks), replays the recorded tokens as a
# batch in ubatches of 16 and of 512 (a whole sequence in one ubatch); the runs must complete without a non-finite logit. That is the
# claim of src/models/qwen4exp.cpp that a chunked prefill carries the PLE history and the pooled indexer keys across ubatches.
# The two Q8_0 models give bit-identical replays (64 of 64 rows), so they must agree in top-1 at every position. The Q4_K_M model
# has BF16 weights, whose batch products depend on the batch size: its replays differ in every row (mean KL 4.8e-3, min cosine 0.97,
# top-1 96.9 %, one low-margin flip), so that test asks top-1 95 % and a mean KL of at most 2e-2 (four times the measured one).
# The generating run's single-token decodes against the whole-sequence replay agree in top-1 in 95 % or more of the positions on
# all three models, so that comparison asks 95 %.
# The Qwen4 indexer's selection is dumped by tsr-idxdump (sw/tools/idxdump.cpp, test_idxdump.py).
#
# test-backend-ops (m7_tests.py ops): one ctest per op filter, Tesseract0 vs CPU on the sim with the
# race detector fatal: every supported case must pass, at least MIN_RUN cases must be supported, the
# unsupported cases are counted and listed (all of them in the build tree's
# sw/ggml-tesseract/backend_ops/<op>.unsupported.txt). FLASH_ATTN_EXT and SET_ROWS are supported only
# on KV-cache tensors (SW §9.3 "KV buffers"; test-backend-ops' tensors are not), so MIN_RUN is 0 there
# and ggml_tesseract_attn covers them; the M7 gate's "test-backend-ops passes every supported op"
# (SW §10.4 item 4) is these ctests plus ggml_tesseract_backend_ops (MUL_MAT).

if (NOT (TARGET ggml AND TARGET ggml-tesseract))
    return()
endif()

# where the build writes the models (also read by other tests: ggml_tesseract_kvstate)
set(TSR_TINY_MODEL_DIR ${CMAKE_BINARY_DIR}/models/tiny)

# Python with numpy that imports gguf-py (the pinned llama.cpp's). Candidates: TSR_TINY_PYTHON, the
# project venv, TSR_REF_MATH_PYTHON, the found python3 (the dev host's first python3 is an unrelated
# venv, which works too as long as it has numpy).
set(TSR_TINY_PYTHON "" CACHE FILEPATH "Python with numpy for gen_tiny_models.py and m7_tests.py")
set(_tiny_gguf_py ${TESSERACT_ROOT}/third_party/llama.cpp/gguf-py)
set(_tiny_candidates "${TSR_TINY_PYTHON}")
if (NOT TSR_TINY_PYTHON)
    set(_tiny_candidates "")
    if (EXISTS ${TESSERACT_ROOT}/build/tools/torchvenv/bin/python)
        list(APPEND _tiny_candidates ${TESSERACT_ROOT}/build/tools/torchvenv/bin/python)
    endif()
    if (TSR_REF_MATH_PYTHON)
        list(APPEND _tiny_candidates ${TSR_REF_MATH_PYTHON})
    endif()
    find_package(Python3 COMPONENTS Interpreter)
    if (Python3_EXECUTABLE)
        list(APPEND _tiny_candidates ${Python3_EXECUTABLE})
    endif()
endif()
set(_tiny_py "")
foreach (_cand ${_tiny_candidates})
    if (NOT _tiny_py)
        execute_process(COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${_tiny_gguf_py} "${_cand}" -c "import numpy, gguf"
                        RESULT_VARIABLE _tiny_rc OUTPUT_QUIET ERROR_QUIET)
        if (_tiny_rc EQUAL 0)
            set(_tiny_py "${_cand}")
        endif()
    endif()
endforeach()

set(_tiny_tests ggml_tesseract_graph_qwen_tiny ggml_tesseract_graph_qwen_tiny_q4k ggml_tesseract_graph_gemma_tiny
                ggml_tesseract_graph_gemma_tiny_shared ggml_tesseract_graph_gemma_tiny_shared_ub1024
                ggml_tesseract_graph_qwen35_tiny ggml_tesseract_graph_qwen35_tiny_s128
                ggml_tesseract_graph_qwen3moe_tiny ggml_tesseract_graph_qwen3moe_tiny_q4k
                ggml_tesseract_cpu_qwen4_tiny ggml_tesseract_cpu_qwen4_tiny_wide ggml_tesseract_cpu_qwen4_tiny_q4km
                ggml_tesseract_graph_qwen4_tiny ggml_tesseract_graph_qwen4_tiny_wide ggml_tesseract_graph_qwen4_tiny_q4km
                ggml_tesseract_qwen4_ple_hop_tiny ggml_tesseract_qwen4_placement
                ggml_tesseract_gen_qwen4_tiny tools_idxdump_qwen4_tiny tools_load_qwen4_tiny_mtp
                ggml_tesseract_m7_tests_selftest ggml_tesseract_iq4nl_encoder)
if (NOT _tiny_py)
    set(_tiny_msg "tiny models: no Python with numpy and gguf-py among '${_tiny_candidates}'; set -DTSR_TINY_PYTHON=<python with numpy> (sw/ggml-tesseract/tests/tiny.cmake)")
    message(WARNING "${_tiny_msg}")
    foreach (_t ${_tiny_tests})
        add_test(NAME ${_t} COMMAND sh -c "echo \"$1\" >&2; exit 1" sh "${_tiny_msg}")
    endforeach()
    return()
endif()
message(STATUS "tiny models: gen_tiny_models.py run by ${_tiny_py}")

set(_tiny_outputs ${TSR_TINY_MODEL_DIR}/qwen2-tiny-q8_0.gguf ${TSR_TINY_MODEL_DIR}/qwen2-tiny-q4_k.gguf
                  ${TSR_TINY_MODEL_DIR}/gemma4-tiny-q8_0.gguf ${TSR_TINY_MODEL_DIR}/gemma4-tiny-moe-q8_0.gguf ${TSR_TINY_MODEL_DIR}/gemma4-tiny-shared-q8_0.gguf
                  ${TSR_TINY_MODEL_DIR}/qwen35-tiny-q8_0.gguf
                  ${TSR_TINY_MODEL_DIR}/qwen35-tiny-s128-q8_0.gguf ${TSR_TINY_MODEL_DIR}/qwen3moe-tiny-q8_0.gguf
                  ${TSR_TINY_MODEL_DIR}/qwen3moe-tiny-q4_k.gguf ${TSR_TINY_MODEL_DIR}/qwen35-tiny-mtp-q8_0.gguf
                  ${TSR_TINY_MODEL_DIR}/qwen35-tiny-s128-mtp-q8_0.gguf
                  ${TSR_TINY_MODEL_DIR}/qwen4-tiny-q8_0.gguf ${TSR_TINY_MODEL_DIR}/qwen4-tiny-wide-q8_0.gguf
                  ${TSR_TINY_MODEL_DIR}/qwen4-tiny-q4km.gguf ${TSR_TINY_MODEL_DIR}/qwen4-tiny-2pool-q8_0.gguf
                  ${TSR_TINY_MODEL_DIR}/qwen4-tiny-mtp-q8_0.gguf ${TSR_TINY_MODEL_DIR}/dflash2-tiny-q8_0.gguf
                  ${TSR_TINY_MODEL_DIR}/tiny-prompts.txt)
add_custom_command(
    OUTPUT ${_tiny_outputs}
    COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${_tiny_gguf_py}
            ${_tiny_py} ${CMAKE_CURRENT_LIST_DIR}/gen_tiny_models.py --out-dir ${TSR_TINY_MODEL_DIR} --check -q
    DEPENDS ${CMAKE_CURRENT_LIST_DIR}/gen_tiny_models.py ${_tiny_gguf_py}/gguf/quants.py ${_tiny_gguf_py}/gguf/gguf_writer.py
    COMMENT "Generating the tiny Qwen2 / Gemma 4 / Qwen3.5 / Qwen3 MoE / Qwen4 GGUFs (SW-21)"
    VERBATIM)
add_custom_target(tsr_tiny_models ALL DEPENDS ${_tiny_outputs})

# The generator is reproducible: the Qwen4 files written again into another directory are the build's files, byte for byte
# (--check also writes every file twice and compares; it also asserts the properties that decide a device path, from each file's
# own metadata and tensor shapes: check_qwen4_contract in gen_tiny_models.py, so a changed generator fails here although --same-as
# compares files of the same generator). The IQ4_NL encoder of their PLE table is the arithmetic of ggml's quantize_row_iq4_nl_ref:
# it is compared with that function in the built libggml-base (ggml_get_type_traits), over blocks of several distributions. A
# block that is not all zero must equal ggml's 18 bytes; an all-zero block (ggml's `continue` leaves its nibbles stale) must equal
# in d and in the dequantized values. One block's difference fails.
add_test(NAME ggml_tesseract_gen_qwen4_tiny
         COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${_tiny_gguf_py}
                 ${_tiny_py} ${CMAKE_CURRENT_LIST_DIR}/gen_tiny_models.py --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/gen_qwen4_tiny
                 --only qwen4-tiny-q8_0.gguf qwen4-tiny-wide-q8_0.gguf qwen4-tiny-q4km.gguf qwen4-tiny-2pool-q8_0.gguf qwen4-tiny-mtp-q8_0.gguf
                 --check --same-as ${TSR_TINY_MODEL_DIR})
set_tests_properties(ggml_tesseract_gen_qwen4_tiny PROPERTIES TIMEOUT 300)
add_test(NAME ggml_tesseract_m7_tests_selftest COMMAND ${_tiny_py} ${CMAKE_CURRENT_LIST_DIR}/m7_tests.py selftest)
if (TARGET ggml-base)
    get_target_property(_ggml_base_type ggml-base TYPE)
    if (_ggml_base_type STREQUAL "SHARED_LIBRARY")
        add_test(NAME ggml_tesseract_iq4nl_encoder
                 COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${_tiny_gguf_py}
                         ${_tiny_py} ${CMAKE_CURRENT_LIST_DIR}/gen_tiny_models.py --selftest-iq4nl $<TARGET_FILE:ggml-base>)
        set_tests_properties(ggml_tesseract_iq4nl_encoder PROPERTIES TIMEOUT 300)
    endif()
endif()

# ---- graph tests (klcheck is created by a deferred call in sw/tools under the same condition) ------
if (TARGET llama)
    set(_tiny_m7 ${CMAKE_CURRENT_LIST_DIR}/m7_tests.py)
    # name | model | --min-kl | --min-top1 (the bounds: header)
    set(_tiny_graph_cases
        "ggml_tesseract_graph_qwen_tiny|qwen2-tiny-q8_0.gguf|0|0.95"
        "ggml_tesseract_graph_qwen_tiny_q4k|qwen2-tiny-q4_k.gguf|0|0.95"
        "ggml_tesseract_graph_gemma_tiny|gemma4-tiny-q8_0.gguf|3e-3|0.95"
        "ggml_tesseract_graph_gemma_tiny_shared|gemma4-tiny-shared-q8_0.gguf|3e-3|0.95"
        "ggml_tesseract_graph_qwen35_tiny|qwen35-tiny-q8_0.gguf|0|0.95"
        "ggml_tesseract_graph_qwen35_tiny_s128|qwen35-tiny-s128-q8_0.gguf|5e-4|0.95"
        "ggml_tesseract_graph_qwen3moe_tiny|qwen3moe-tiny-q8_0.gguf|1e-3|0.95"
        "ggml_tesseract_graph_qwen3moe_tiny_q4k|qwen3moe-tiny-q4_k.gguf|1e-3|0.95"
        "ggml_tesseract_graph_qwen4_tiny|qwen4-tiny-q8_0.gguf|3e-2|0.85"
        "ggml_tesseract_graph_qwen4_tiny_wide|qwen4-tiny-wide-q8_0.gguf|1e-2|0.90"
        "ggml_tesseract_graph_qwen4_tiny_q4km|qwen4-tiny-q4km.gguf|8e-2|0.85"
        "ggml_tesseract_graph_qwen4_tiny_2pool|qwen4-tiny-2pool-q8_0.gguf|3e-1|0.75")
    foreach (_case ${_tiny_graph_cases})
        string(REPLACE "|" ";" _f "${_case}")
        list(GET _f 0 _name)
        list(GET _f 1 _model)
        list(GET _f 2 _min_kl)
        list(GET _f 3 _min_top1)
        set(_cells_arg "")
        if (_model MATCHES "^qwen35")
            set(_cells_arg --gdn-cells all)   # SW-82: every GATED_DELTA_NET record runs on its state cache cell
        endif()
        if (_model MATCHES "^qwen4")
            # the floor of a PLE model is no measure (the text above); one launch and one device split per decode token; prefill any
            set(_cells_arg --no-floor --launches-per-decode 1 --prefill any)
            # a prefill graph has one Tesseract split, and one more for each sparse-attention layer whose indexer the CPU runs above T_MAX tokens
            # (SW-127); the 2-pool model has two such layers
            if (_model MATCHES "2pool")
                list(APPEND _cells_arg --max-prefill-splits 3)
            else()
                list(APPEND _cells_arg --max-prefill-splits 2)
            endif()
        endif()
        add_test(NAME ${_name}
                 COMMAND ${_tiny_py} ${_tiny_m7} graph --klcheck $<TARGET_FILE:klcheck>
                         --model ${TSR_TINY_MODEL_DIR}/${_model} --prompts ${TSR_TINY_MODEL_DIR}/tiny-prompts.txt
                         --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/${_name}
                         --n-prompts 4 -n 17 --prompt-tail 8 -ub 16 -t 4 --min-decodes 64
                         --min-kl ${_min_kl} --min-top1 ${_min_top1} ${_cells_arg})
        set(_timeout 300)
        if (_model MATCHES "^qwen4")
            set(_timeout 900)      # 30 to 90 s alone (prompts of 254 and 335 tokens in ubatches of 16), several times that on a loaded host
        endif()
        if (_model MATCHES "^qwen35")
            set(_timeout 900)      # S_v 128: 40 s alone, several times that on a loaded host
            # SW-82: the same run with TSR_GDN_CELL=0 has the gather and the copy back (the three passes of the pinned graph)
            add_test(NAME ${_name}_nocell
                     COMMAND ${_tiny_py} ${_tiny_m7} graph --klcheck $<TARGET_FILE:klcheck>
                             --model ${TSR_TINY_MODEL_DIR}/${_model} --prompts ${TSR_TINY_MODEL_DIR}/tiny-prompts.txt
                             --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/${_name}_nocell
                             --n-prompts 4 -n 17 --prompt-tail 8 -ub 16 -t 4 --min-decodes 64
                             --min-kl ${_min_kl} --min-top1 ${_min_top1} --gdn-cells none)
            set_tests_properties(${_name}_nocell PROPERTIES TIMEOUT ${_timeout}
                                 ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;TSR_GDN_CELL=0")
        endif()
        set_tests_properties(${_name} PROPERTIES TIMEOUT ${_timeout} ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal")
    endforeach()
    # SW-92, SW-94: the device output with and without the MUL_MAT deferral (TSR_MM_DEFER=0 lowers every MUL_MAT as one record) is bit-identical:
    # klcheck generates two prompts (prefill in ubatches of 16 tokens, then single-token decodes) with the default and with the knob off on the
    # dense (Qwen2), Gemma 4, Qwen3.5 (Gated DeltaNet) and MoE tiny models, and `klcheck compare --expect-identical` compares the logits. The default run
    # must have launched MUL_MAT_BEGIN / MUL_MAT_END records, the other none, with the same launches and the same other records.
    foreach (_m qwen2-tiny-q8_0 gemma4-tiny-q8_0 qwen35-tiny-q8_0 qwen3moe-tiny-q8_0)
        string(REPLACE "-tiny-q8_0" "" _short ${_m})
        # T_MAX 4 with ubatches of 16 tokens (a prefill ubatch is several T-tiles: those MUL_MATs stay one record), and T_MAX 8 with ubatches of
        # 8 (a prefill ubatch is one tile, so its MUL_MATs are split too)
        foreach (_v "|16|" "_tmax8|8|TSR_SIM_TMAX=8")
            string(REPLACE "|" ";" _vf "${_v}")
            list(GET _vf 0 _sfx)
            list(GET _vf 1 _ub)
            list(GET _vf 2 _tm)
            add_test(NAME ggml_tesseract_defer_${_short}${_sfx}
                     COMMAND ${_tiny_py} ${_tiny_m7} defer --klcheck $<TARGET_FILE:klcheck>
                             --model ${TSR_TINY_MODEL_DIR}/${_m}.gguf --prompts ${TSR_TINY_MODEL_DIR}/tiny-prompts.txt
                             --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/ggml_tesseract_defer_${_short}${_sfx}
                             --n-prompts 2 -n 9 --prompt-tail 8 -ub ${_ub} -t 4 --min-pairs 1)
            set_tests_properties(ggml_tesseract_defer_${_short}${_sfx} PROPERTIES TIMEOUT 900
                                 ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;${_tm}")
        endforeach()
    endforeach()
    # The same with the lists cut after 7 records (TSR_OPL_SPLIT, T_MAX 8, ubatches of 8): the builder adds the END of every open BEGIN before each
    # cut, so a BEGIN and its END are always in one list, and the output does not depend on where the lists are cut.
    foreach (_m gemma4-tiny-q8_0 qwen35-tiny-q8_0 qwen3moe-tiny-q8_0)
        string(REPLACE "-tiny-q8_0" "" _short ${_m})
        add_test(NAME ggml_tesseract_defer_${_short}_split
                 COMMAND ${_tiny_py} ${_tiny_m7} defer --klcheck $<TARGET_FILE:klcheck>
                         --model ${TSR_TINY_MODEL_DIR}/${_m}.gguf --prompts ${TSR_TINY_MODEL_DIR}/tiny-prompts.txt
                         --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/ggml_tesseract_defer_${_short}_split
                         --n-prompts 2 -n 9 --prompt-tail 8 -ub 8 -t 4 --min-pairs 1 --split)
        set_tests_properties(ggml_tesseract_defer_${_short}_split PROPERTIES TIMEOUT 900
                             ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;TSR_SIM_TMAX=8;TSR_OPL_SPLIT=7")
    endforeach()
    # Tesseract Pivot, the graph scheduler (docs/design/07-graph-scheduler.md): the device output with the pass (the default) and with TSR_PIVOT=0
    # is bit-identical, launch for launch, for the prompt (ubatches of 16 tokens), the single-token decodes and a replay in verification
    # windows of 4 tokens (the batches of speculative decoding, T_MAX 4); the pass must have moved nodes. The MoE model with the dense FFN
    # beside its experts and the Qwen3.5 model also have the pass's mark checked in the decode launch's records: the dense gate product is a
    # MUL_MAT_BEGIN in front of MOE_ROUTE and its MUL_MAT_END comes after the MUL_MAT_ID records; the z product is a MUL_MAT_BEGIN in front of the
    # GATED_DELTA_NET record with its MUL_MAT_END behind it.
    # name | model | --min-moves | extra arguments
    foreach (_pv "qwen2|qwen2-tiny-q8_0|0|" "gemma4|gemma4-tiny-q8_0|1|" "gemma4moe|gemma4-tiny-moe-q8_0|1|--expect=moe"
                 "qwen35|qwen35-tiny-q8_0|1|--expect=gdn" "qwen3moe|qwen3moe-tiny-q8_0|0|"
                 "qwen4|qwen4-tiny-q8_0|1|--expect=qsa" "qwen4two|qwen4-tiny-2pool-q8_0|1|--expect=qsa")
        string(REPLACE "|" ";" _pvf "${_pv}")
        list(GET _pvf 0 _pvn)
        list(GET _pvf 1 _pvm)
        list(GET _pvf 2 _pvmin)
        list(LENGTH _pvf _pvlen)
        set(_pvx "")
        if (_pvlen GREATER 3)
            list(GET _pvf 3 _pvx)
        endif()
        add_test(NAME ggml_tesseract_pivot_${_pvn}
                 COMMAND ${_tiny_py} ${_tiny_m7} pivot --klcheck $<TARGET_FILE:klcheck>
                         --model ${TSR_TINY_MODEL_DIR}/${_pvm}.gguf --prompts ${TSR_TINY_MODEL_DIR}/tiny-prompts.txt
                         --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/ggml_tesseract_pivot_${_pvn}
                         --n-prompts 2 -n 9 --prompt-tail 8 -ub 16 -t 4 --min-moves ${_pvmin} --verify-k 3 ${_pvx})
        set_tests_properties(ggml_tesseract_pivot_${_pvn} PROPERTIES TIMEOUT 900
                             ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;TSR_SIM_TMAX=4")
    endforeach()
    # SW-83: klcheck's verification windows (--verify-k 3): the recorded tokens of the plain device run decoded in windows of 4
    # tokens, every row an output, the accepted length cycling through 0 .. 3 (wrong tokens behind it, a rollback to the
    # recurrent snapshot). The rows must meet klcheck's criterion against the CPU (the openTPU absolute bound: the tiny
    # models' floors are small) and must be bit-identical to the plain device run (T_MAX 4: a window is one pass).
    foreach (_m qwen35-tiny-mtp-q8_0 qwen35-tiny-s128-mtp-q8_0)
        add_test(NAME ggml_tesseract_verify_${_m}
                 COMMAND klcheck all -m ${TSR_TINY_MODEL_DIR}/${_m}.gguf --prompts ${TSR_TINY_MODEL_DIR}/tiny-prompts.txt
                         --n-prompts 4 -n 17 --prompt-tail 8 -ub 16 -t 4 --phase m7 --verify-k 3 --verify-identical
                         --min-kl 1e-3 --min-top1 0.95)
        set_tests_properties(ggml_tesseract_verify_${_m} PROPERTIES TIMEOUT 900
                             ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;TSR_SIM_TMAX=4")
    endforeach()
    # Qwen4 (llama.cpp "qwen4exp") on the CPU: the chunked prefill against the whole-sequence prefill (the text above, m7_tests.py cpu-ubatch).
    # The wide model keeps 64 pools: its two long prompts (254 and 335 tokens) fill 64 pools only near their end.
    foreach (_q4 "ggml_tesseract_cpu_qwen4_tiny|qwen4-tiny-q8_0.gguf|"
                 "ggml_tesseract_cpu_qwen4_tiny_wide|qwen4-tiny-wide-q8_0.gguf|"
                 "ggml_tesseract_cpu_qwen4_tiny_q4km|qwen4-tiny-q4km.gguf|--min-top1-chunked;0.95;--max-kl-chunked;2e-2")
        string(REPLACE "|" ";" _f "${_q4}")
        list(GET _f 0 _name)
        list(GET _f 1 _model)
        list(SUBLIST _f 2 -1 _q4_extra)         # the options after the second "|" (an empty field is no element)
        add_test(NAME ${_name}
                 COMMAND ${_tiny_py} ${_tiny_m7} cpu-ubatch --klcheck $<TARGET_FILE:klcheck>
                         --model ${TSR_TINY_MODEL_DIR}/${_model} --prompts ${TSR_TINY_MODEL_DIR}/tiny-prompts.txt
                         --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/${_name}
                         --n-prompts 4 -n 9 --prompt-tail 8 -ub 16 --ub-big 512 -t 4 ${_q4_extra})
        set_tests_properties(${_name} PROPERTIES TIMEOUT 900 ENVIRONMENT "TSR_DEVICE=none")
    endforeach()
    # SW-120: the PLE convolution writes its result through the device scratch when its tensor lies over the window the record reads
    # (ggml-alloc frees the window after the IM2COL). TSR_PLE_CONV_HOP=1 takes that form for every graph: the logits of the whole model
    # must not change by a bit, and the log must show it (the default run has no such line).
    add_test(NAME ggml_tesseract_qwen4_ple_hop_tiny
             COMMAND ${_tiny_py} ${_tiny_m7} knob --klcheck $<TARGET_FILE:klcheck>
                     --model ${TSR_TINY_MODEL_DIR}/qwen4-tiny-q8_0.gguf --prompts ${TSR_TINY_MODEL_DIR}/tiny-prompts.txt
                     --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/ggml_tesseract_qwen4_ple_hop_tiny
                     --n-prompts 2 -n 9 --prompt-tail 8 -ub 16 -t 4 --env TSR_PLE_CONV_HOP=1 --expect-log "\\(through the scratch\\)")
    set_tests_properties(ggml_tesseract_qwen4_ple_hop_tiny PROPERTIES TIMEOUT 900 ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal")
    # SW-130, PV-22: the choices of the Qwen4 decode lowering change no bit. The qkvz weight of a Gated DeltaNet layer is stored in two blocks by
    # default when its z block is large (TSR_QKVZ_SPLIT_MIN_KIB=0 for the tiny models; the weight line says so) and lowered as two deferred records; TSR_QKVZ_SPLIT=0 keeps the weight whole (the old lowering) and
    # TSR_QKVZ_SPLIT=2 defers the qkv block only. TSR_PIVOT_GATE=0 leaves the gate chain and the views as llama.cpp orders them (the pass
    # still runs): the logits are the default's, launch for launch.
    foreach (_m qwen4-tiny-q8_0 qwen4-tiny-q4km)
        string(REPLACE "qwen4-tiny-" "" _ms ${_m})
        add_test(NAME ggml_tesseract_qwen4_qkvz_split0_${_ms}
                 COMMAND ${_tiny_py} ${_tiny_m7} knob --klcheck $<TARGET_FILE:klcheck>
                         --model ${TSR_TINY_MODEL_DIR}/${_m}.gguf --prompts ${TSR_TINY_MODEL_DIR}/tiny-prompts.txt
                         --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/ggml_tesseract_qwen4_qkvz_split0_${_ms}
                         --n-prompts 2 -n 9 --prompt-tail 8 -ub 16 -t 4 --env TSR_QKVZ_SPLIT=0 --expect-log-default "in blocks of [0-9]+ and [0-9]+ rows")
        add_test(NAME ggml_tesseract_qwen4_qkvz_split2_${_ms}
                 COMMAND ${_tiny_py} ${_tiny_m7} knob --klcheck $<TARGET_FILE:klcheck>
                         --model ${TSR_TINY_MODEL_DIR}/${_m}.gguf --prompts ${TSR_TINY_MODEL_DIR}/tiny-prompts.txt
                         --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/ggml_tesseract_qwen4_qkvz_split2_${_ms}
                         --n-prompts 2 -n 9 --prompt-tail 8 -ub 16 -t 4 --env TSR_QKVZ_SPLIT=2 --expect-log "\\(qkv block deferred\\)")
        add_test(NAME ggml_tesseract_qwen4_pivot_gate0_${_ms}
                 COMMAND ${_tiny_py} ${_tiny_m7} knob --klcheck $<TARGET_FILE:klcheck>
                         --model ${TSR_TINY_MODEL_DIR}/${_m}.gguf --prompts ${TSR_TINY_MODEL_DIR}/tiny-prompts.txt
                         --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/ggml_tesseract_qwen4_pivot_gate0_${_ms}
                         --n-prompts 2 -n 9 --prompt-tail 8 -ub 16 -t 4 --env TSR_PIVOT_GATE=0)
        set_tests_properties(ggml_tesseract_qwen4_qkvz_split0_${_ms} ggml_tesseract_qwen4_qkvz_split2_${_ms} ggml_tesseract_qwen4_pivot_gate0_${_ms}
                             PROPERTIES TIMEOUT 900 ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;TSR_QKVZ_SPLIT_MIN_KIB=0")
    endforeach()
    # The Qwen4 models at T_MAX 4 with ubatches of 4 tokens: a prefill ubatch is the full form of the indexer (QSA_SCORE and QSA_SELECT, rows
    # of several tokens, several pools visible per row), the decode token the same with one row. The bounds are those of T_MAX 1.
    foreach (_c "ggml_tesseract_graph_qwen4_tiny_tmax4|qwen4-tiny-q8_0.gguf|3e-2|0.85"
                "ggml_tesseract_graph_qwen4_tiny_wide_tmax4|qwen4-tiny-wide-q8_0.gguf|1e-2|0.90"
                "ggml_tesseract_graph_qwen4_tiny_q4km_tmax4|qwen4-tiny-q4km.gguf|8e-2|0.85"
                "ggml_tesseract_graph_qwen4_tiny_2pool_tmax4|qwen4-tiny-2pool-q8_0.gguf|3e-1|0.75")
        string(REPLACE "|" ";" _f "${_c}")
        list(GET _f 0 _name)
        list(GET _f 1 _model)
        list(GET _f 2 _min_kl)
        list(GET _f 3 _min_top1)
        add_test(NAME ${_name}
                 COMMAND ${_tiny_py} ${_tiny_m7} graph --klcheck $<TARGET_FILE:klcheck>
                         --model ${TSR_TINY_MODEL_DIR}/${_model} --prompts ${TSR_TINY_MODEL_DIR}/tiny-prompts.txt
                         --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/${_name}
                         --n-prompts 4 -n 17 --prompt-tail 8 -ub 4 -t 4 --min-decodes 64
                         --min-kl ${_min_kl} --min-top1 ${_min_top1} --no-floor --launches-per-decode 1 --prefill any
                         --max-prefill-splits 1)
        set_tests_properties(${_name} PROPERTIES TIMEOUT 1800 ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;TSR_SIM_TMAX=4")
    endforeach()
    # SW-122 to SW-126: the device logits with every new kind on, against those with one turned off (the CPU then runs the decomposed form of that
    # kind's chain). klcheck generates with all the kinds, then replays the same tokens with TSR_KINDS=all,-X, and compares the logits.
    #   HC_MIX, HC_POST, both: bit for bit (the decomposed chains are the kinds' own order of operations; the sum of four -0 is the one corner
    #                          where they differ, and the tiny models do not reach it). At more than one token the CPU's SILU, SIGMOID and its
    #                          contraction of x p + r are the decomposed chain's, so the logits of a long prompt can move by a rounding (a prompt of
    #                          335 tokens against the CPU's chain: one of 96 rows, mean KL 2e-6); the prompts of these tests do not reach it.
    #                          Against the lowering before SW-127 (prefill ubatches ran the mixer and the combine as the decomposed chain, in several splits),
    #                          the Qwen4 prefill, verify and multi-sequence logits move by this rounding and by the combine's two roundings of HC_POST
    #                          (TSR_KINDS=all,-HC_POST gives the old bits again): qwen4-tiny 75 of 75 rows bit-identical, wide 64 of 75, q4km 65 of 75,
    #                          2pool 45 of 75 (a near tie in an early row moves the pool selection of the layers behind it: max KL 6e-2, one top-1 flip);
    #                          the README models do not move, and the mean KL against the CPU is no larger (2pool 8.5e-2 against 8.7e-2)
    #   QSA_SCORE (with QSA_SELECT): the indexer cache then lives in host memory and the CPU selects the pools. The narrow model (4 pools kept) gives
    #                          the same logits bit for bit: the device's selection is the CPU's at every token of these prompts. The wide model (64 pools; four
    #                          prompts, the fourth of 335 tokens so that its selection is active) differs in 3 to 5 of 64 rows (a pool at a near tie: the
    #                          device's mean of four keys rounds once, the CPU's three times): a mean KL of 1.5e-4, every top-1; the bound is 5e-4. The
    #                          two-pool model has a layer behind its first k-pool layer: a near tie in an early row changes the recurrent states and the
    #                          KV of the layers behind it, so later rows move by a little (mean KL 4e-3 at T_MAX 1 and 1.3e-2 at T_MAX 4, bound 5e-2). A
    #                          random schedule of the simulator and TSR_PIVOT=0 give its default logits bit for bit
    #   PLE_GATE: the CPU's square root and sigmoid are not the device's; the logits agree to a mean KL of 1.3e-5 and every top-1
    add_test(NAME ggml_tesseract_qwen4_kind_hc_mix_tiny
             COMMAND ${_tiny_py} ${_tiny_m7} knob --klcheck $<TARGET_FILE:klcheck>
                     --model ${TSR_TINY_MODEL_DIR}/qwen4-tiny-q8_0.gguf --prompts ${TSR_TINY_MODEL_DIR}/tiny-prompts.txt
                     --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/ggml_tesseract_qwen4_kind_hc_mix_tiny
                     --n-prompts 2 -n 9 --prompt-tail 8 -ub 16 -t 4 --env TSR_KINDS=all,-HC_MIX
                     --expect-log-default "^\\[tesseract\\] HC_MIX ")
    add_test(NAME ggml_tesseract_qwen4_kind_hc_post_tiny
             COMMAND ${_tiny_py} ${_tiny_m7} knob --klcheck $<TARGET_FILE:klcheck>
                     --model ${TSR_TINY_MODEL_DIR}/qwen4-tiny-q8_0.gguf --prompts ${TSR_TINY_MODEL_DIR}/tiny-prompts.txt
                     --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/ggml_tesseract_qwen4_kind_hc_post_tiny
                     --n-prompts 2 -n 9 --prompt-tail 8 -ub 16 -t 4 --env TSR_KINDS=all,-HC_POST
                     --expect-log-default "^\\[tesseract\\] HC_POST ")
    add_test(NAME ggml_tesseract_qwen4_kind_hc_both_tiny
             COMMAND ${_tiny_py} ${_tiny_m7} knob --klcheck $<TARGET_FILE:klcheck>
                     --model ${TSR_TINY_MODEL_DIR}/qwen4-tiny-q8_0.gguf --prompts ${TSR_TINY_MODEL_DIR}/tiny-prompts.txt
                     --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/ggml_tesseract_qwen4_kind_hc_both_tiny
                     --n-prompts 2 -n 9 --prompt-tail 8 -ub 16 -t 4 --env TSR_KINDS=all,-HC_MIX,-HC_POST
                     --expect-log-default "^\\[tesseract\\] HC_(MIX|POST) ")
    # the same at T_MAX 4 and 8 with ubatches of 16 tokens: a prefill ubatch is several tiles of the mixer's and the combine's records
    foreach (_tm 4 8)
        add_test(NAME ggml_tesseract_qwen4_kind_hc_both_tmax${_tm}_tiny
                 COMMAND ${_tiny_py} ${_tiny_m7} knob --klcheck $<TARGET_FILE:klcheck>
                         --model ${TSR_TINY_MODEL_DIR}/qwen4-tiny-q8_0.gguf --prompts ${TSR_TINY_MODEL_DIR}/tiny-prompts.txt
                         --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/ggml_tesseract_qwen4_kind_hc_both_tmax${_tm}_tiny
                         --n-prompts 2 -n 9 --prompt-tail 8 -ub 16 -t 4 --env TSR_KINDS=all,-HC_MIX,-HC_POST
                         --expect-log-default "^\\[tesseract\\] HC_(MIX|POST) ")
        set_tests_properties(ggml_tesseract_qwen4_kind_hc_both_tmax${_tm}_tiny PROPERTIES TIMEOUT 900
                             ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;TSR_SIM_TMAX=${_tm}")
    endforeach()
    # the hyper-connection area grows (SW-127): TSR_TEST_HC_STEP_KIB=1 makes its floor and its step 1 KiB (16 tokens at two lines of 64 bytes), and the four
    # prompts of hc-grow-prompts.txt (a short one, one of two dozen tokens, a long one, the short one again) in ubatches of 32 tokens take three areas, 1,
    # 3 and 6 KiB. The logits equal the default's bit for bit (the area is somewhere else), and the log says that the area was replaced at least twice
    # with rising sizes and placement epochs (the epoch moves when a window is replaced, since the cached plans name the old one) and that the last holds
    # two lines for each token of the 32 (4 KiB): an area of one line per token, or one whose replacement does not move the epoch, fails.
    file(WRITE ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/hc-grow-prompts.txt
         "# prompts of ggml_tesseract_qwen4_hc_grow_*: a short one, a medium one, a long one, the short one again\n"
         "the cat sat.\n"
         "the cat sat on the mat and the dog ran.\n"
         "the cat sat on the mat and the dog ran in the park, while the bird sang a little song, and the river starts high in the hills where the snow melts.\n"
         "the cat sat.\n")
    foreach (_tm 1 4)
        add_test(NAME ggml_tesseract_qwen4_hc_grow_tmax${_tm}_tiny
                 COMMAND ${_tiny_py} ${_tiny_m7} knob --klcheck $<TARGET_FILE:klcheck>
                         --model ${TSR_TINY_MODEL_DIR}/qwen4-tiny-q8_0.gguf --prompts ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/hc-grow-prompts.txt
                         --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/ggml_tesseract_qwen4_hc_grow_tmax${_tm}_tiny
                         --n-prompts 4 -n 3 --prompt-tail 3 -ub 32 -t 4 --env TSR_TEST_HC_STEP_KIB=1
                         --expect-hc-growth 2 --hc-min-bytes 4096)
        set_tests_properties(ggml_tesseract_qwen4_hc_grow_tmax${_tm}_tiny PROPERTIES TIMEOUT 900
                             ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;TSR_SIM_TMAX=${_tm}")
    endforeach()
    add_test(NAME ggml_tesseract_qwen4_kind_ple_gate_tiny
             COMMAND ${_tiny_py} ${_tiny_m7} knob --klcheck $<TARGET_FILE:klcheck>
                     --model ${TSR_TINY_MODEL_DIR}/qwen4-tiny-q8_0.gguf --prompts ${TSR_TINY_MODEL_DIR}/tiny-prompts.txt
                     --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/ggml_tesseract_qwen4_kind_ple_gate_tiny
                     --n-prompts 2 -n 9 --prompt-tail 8 -ub 16 -t 4 --env TSR_KINDS=all,-PLE_GATE
                     --expect-log-default "^\\[tesseract\\] PLE_GATE " --close-kl 1e-4 --close-top1 0.97)
    # the indexer off at T_MAX 1 (decode token: the full form with one row; prefill: the stores alone) and at T_MAX 4 with ubatches of 4 tokens (prefill:
    # the full form with up to four rows); the first run must launch QSA_SCORE records and the second none
    foreach (_c "qsa|qwen4-tiny-q8_0.gguf|16|TSR_SIM_TMAX=1|0" "qsa_wide|qwen4-tiny-wide-q8_0.gguf|16|TSR_SIM_TMAX=1|5e-4"
                "qsa_tmax4|qwen4-tiny-q8_0.gguf|4|TSR_SIM_TMAX=4|0" "qsa_wide_tmax4|qwen4-tiny-wide-q8_0.gguf|4|TSR_SIM_TMAX=4|5e-4"
                "qsa_2pool|qwen4-tiny-2pool-q8_0.gguf|16|TSR_SIM_TMAX=1|5e-2" "qsa_2pool_tmax4|qwen4-tiny-2pool-q8_0.gguf|4|TSR_SIM_TMAX=4|5e-2")
        string(REPLACE "|" ";" _f "${_c}")
        list(GET _f 0 _n)
        list(GET _f 1 _model)
        list(GET _f 2 _ub)
        list(GET _f 3 _tm)
        list(GET _f 4 _kl)
        set(_close "")
        set(_nprompts 2)
        if (_n MATCHES "wide")             # four prompts: the fourth has 335 tokens, 83 pools of 64 kept, so the wide model's selection is active in its last rows
            set(_nprompts 4)
        endif()
        if (NOT _kl STREQUAL "0")
            # the wide model keeps 64 pools: a pool at a near tie moves one row. The two-pool model has a layer after the first QSA layer: a pool at a
            # near tie in an early row changes the recurrent states and the KV of the layers behind it, so later rows move by a little (no bit identity)
            set(_close --close-kl ${_kl} --close-top1 0.97)
            if (_n STREQUAL "qsa_wide" OR _n STREQUAL "qsa_wide_tmax4")
                list(APPEND _close --close-identical 0.85)
            endif()
        endif()
        add_test(NAME ggml_tesseract_qwen4_kind_${_n}_tiny
                 COMMAND ${_tiny_py} ${_tiny_m7} knob --klcheck $<TARGET_FILE:klcheck>
                         --model ${TSR_TINY_MODEL_DIR}/${_model} --prompts ${TSR_TINY_MODEL_DIR}/tiny-prompts.txt
                         --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/ggml_tesseract_qwen4_kind_${_n}_tiny
                         --n-prompts ${_nprompts} -n 9 --prompt-tail 8 -ub ${_ub} -t 4 --env TSR_KINDS=all,-QSA_SCORE,-QSA_SELECT
                         --expect-log-default "^\\[tesseract\\] QSA_SCORE " ${_close})
        set_tests_properties(ggml_tesseract_qwen4_kind_${_n}_tiny PROPERTIES TIMEOUT 1800 ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;${_tm}")
    endforeach()
    # Two k-pool layers share one device area (scores, mask, descriptor, mask summary and the copies of the inputs and the raw keys): layer 7's records
    # rewrite what layer 3's FLASH_ATTN read, and the records order that by the area's hazards. A random schedule of the simulator's units and the pass
    # of Tesseract Pivot moved off must give the default's logits bit for bit (every one of the model's two indexers selects: 4 of 64 pools).
    foreach (_c "sched|TSR_SIM_SCHED=random:5|TSR_SIM_TMAX=4|4" "sched_tmax1|TSR_SIM_SCHED=random:9|TSR_SIM_TMAX=1|16"
                "pivot|TSR_PIVOT=0|TSR_SIM_TMAX=4|4")
        string(REPLACE "|" ";" _f "${_c}")
        list(GET _f 0 _n)
        list(GET _f 1 _knob)
        list(GET _f 2 _tm)
        list(GET _f 3 _ub)
        set(_expect "")
        if (_n STREQUAL "pivot")            # the pass's lines (TSR_DEBUG=1) are only in the default run
            set(_expect --expect-log-default "^\\[tesseract\\] pivot")
        endif()
        add_test(NAME ggml_tesseract_qwen4_2pool_${_n}
                 COMMAND ${_tiny_py} ${_tiny_m7} knob --klcheck $<TARGET_FILE:klcheck>
                         --model ${TSR_TINY_MODEL_DIR}/qwen4-tiny-2pool-q8_0.gguf --prompts ${TSR_TINY_MODEL_DIR}/tiny-prompts.txt
                         --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/ggml_tesseract_qwen4_2pool_${_n}
                         --n-prompts 2 -n 9 --prompt-tail 8 -ub ${_ub} -t 4 --env ${_knob} ${_expect})
        set_tests_properties(ggml_tesseract_qwen4_2pool_${_n} PROPERTIES TIMEOUT 1800 ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;${_tm}")
    endforeach()
    set_tests_properties(ggml_tesseract_qwen4_kind_hc_mix_tiny ggml_tesseract_qwen4_kind_hc_post_tiny ggml_tesseract_qwen4_kind_hc_both_tiny
                         ggml_tesseract_qwen4_kind_ple_gate_tiny PROPERTIES TIMEOUT 900 ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal")
    # SW-117, SW-120: the placement of the Qwen4 weights in the ggml-org recipe's types (qwen4-tiny-q4km): the grouped-norm gammas
    # ([n_embd, 4] float: 4 layers x 2 mixers, the head's, the PLE's three: 8 + 1 + 3 = 12) stay raw rows in device memory, never a Q8_0
    # matrix (a 2-D float weight of fewer than 16 rows is a gain table); the PLE convolution's BF16 taps are kept as the SSM_CONV kernel's
    # tap rows; the BF16 matrices (hc_ffn_up, hc_ffn_down_inject x 4 layers, output_hc_down and _up, ssm_beta_alpha x 3, indexer q and
    # k projections: 15) convert to Q8_0 at load, and so do the four F32 routers (ffn_gate_inp). The completion must exit with 0.
    if (TARGET llama-completion AND TSR_FW_ELF)
        add_test(NAME ggml_tesseract_qwen4_placement
                 COMMAND sh -c "TSR_DEBUG=1 $1 -m $2 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 128 --temp 0 -n 3 -no-cnv -p hello < /dev/null > $3 2>&1 && \
                                [ \"$(grep -cE '^\\[tesseract\\] raw  *(blk\\.[0-9]*\\.)?(hc_attn_norm|hc_ffn_norm|ple_norm_key|ple_norm_query|ple_norm_conv|output_hc_norm)\\.weight  *f32  *\\[256,4,1,1\\]' $3)\" = 12 ] && \
                                [ \"$(grep -cE '^\\[tesseract\\] weight .*_norm[a-z_]*\\.weight' $3)\" = 0 ] && \
                                [ \"$(grep -cE '^\\[tesseract\\] raw  *blk\\.1\\.ple_conv1d\\.weight  *bf16 .*convolution taps' $3)\" = 1 ] && \
                                [ \"$(grep -cE '^\\[tesseract\\] weight .* bf16 .*\\(converted\\)' $3)\" = 15 ] && \
                                [ \"$(grep -cE '^\\[tesseract\\] weight  *blk\\.[0-9]*\\.ffn_gate_inp\\.weight  *f32 .*\\(converted\\)' $3)\" = 4 ]"
                         sh $<TARGET_FILE:llama-completion> ${TSR_TINY_MODEL_DIR}/qwen4-tiny-q4km.gguf
                         ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/qwen4_placement.log)
        set_tests_properties(ggml_tesseract_qwen4_placement PROPERTIES TIMEOUT 300
                             ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;TSR_SIM_TMAX=4;LLAMA_ATTN_ROT_DISABLE=1")
    endif()
    # tsr-idxdump and its report on the narrow and the wide model (the header of sw/tools/test_idxdump.py)
    add_test(NAME tools_idxdump_qwen4_tiny
             COMMAND ${_tiny_py} ${TESSERACT_ROOT}/sw/tools/test_idxdump.py --tool $<TARGET_FILE:tsr-idxdump>
                     --report ${TESSERACT_ROOT}/sw/tools/idxdump_report.py --python ${_tiny_py}
                     --narrow ${TSR_TINY_MODEL_DIR}/qwen4-tiny-q8_0.gguf --wide ${TSR_TINY_MODEL_DIR}/qwen4-tiny-wide-q8_0.gguf
                     --prompts ${TSR_TINY_MODEL_DIR}/tiny-prompts.txt --out-dir ${CMAKE_BINARY_DIR}/sw/tools/idxdump_qwen4_tiny)
    set_tests_properties(tools_idxdump_qwen4_tiny PROPERTIES TIMEOUT 600 ENVIRONMENT "TSR_DEVICE=none")
    # The multi-token-prediction sidecar (block_count 5 with blk.4 alone: four trunk layers and one nextn layer) loads with the b13085 loader, and the trunk file with its MTP flag.
    add_test(NAME tools_load_qwen4_tiny_mtp
             COMMAND ${CMAKE_COMMAND} -DTOOL=$<TARGET_FILE:tsr-idxdump> -DDIR=${TSR_TINY_MODEL_DIR}
                     -P ${CMAKE_CURRENT_LIST_DIR}/load_qwen4_mtp.cmake)
    set_tests_properties(tools_load_qwen4_tiny_mtp PROPERTIES TIMEOUT 120 ENVIRONMENT "TSR_DEVICE=none")
    # SW-43: a prefill ubatch of 692 tokens (the first four prompts joined, -ub 1024): its
    # FLASH_ATTN needs 174 MSUM + 87 FA_NEW preload lines (> 256, one list), so supports_op
    # keeps it on the CPU (extra launches in that prefill, reported, not checked); the decodes stay one
    # launch each and the KL criterion holds.
    add_test(NAME ggml_tesseract_graph_qwen_tiny_ub1024
             COMMAND ${_tiny_py} ${_tiny_m7} graph --klcheck $<TARGET_FILE:klcheck>
                     --model ${TSR_TINY_MODEL_DIR}/qwen2-tiny-q8_0.gguf --prompts ${TSR_TINY_MODEL_DIR}/tiny-prompts.txt
                     --join-prompts 4 --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/ggml_tesseract_graph_qwen_tiny_ub1024
                     --n-prompts 1 -n 17 --prompt-tail 8 -ub 1024 -t 4 --min-decodes 16 --prefill any
                     --min-prefill-tokens 681 --min-kl 0 --min-top1 0.95)
    set_tests_properties(ggml_tesseract_graph_qwen_tiny_ub1024 PROPERTIES TIMEOUT 300
                         ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal")
    # KV sharing across list cuts (SW-43, SW §9.3 FA_NEW): the tiny Gemma 4 whose last two layers attend to the K and V planes of the
    # first two, a prefill ubatch of 365 tokens (the first three prompts joined, -ub 1024): the owner layers' FLASH_ATTNs take 138
    # preload lines each, so the op lists are cut (2 launches). The sharing layers' FLASH_ATTNs, with the pruned output row only (patch
    # 0002, SW-111), sit in the later list and name the SET_ROWS indices of the owner layers as their new cells (FA_NEW, read from the
    # backend's copy of those indices). Then the decodes (one launch each).
    add_test(NAME ggml_tesseract_graph_gemma_tiny_shared_ub1024
             COMMAND ${_tiny_py} ${_tiny_m7} graph --klcheck $<TARGET_FILE:klcheck>
                     --model ${TSR_TINY_MODEL_DIR}/gemma4-tiny-shared-q8_0.gguf --prompts ${TSR_TINY_MODEL_DIR}/tiny-prompts.txt
                     --join-prompts 3 --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/ggml_tesseract_graph_gemma_tiny_shared_ub1024
                     --n-prompts 1 -n 17 --prompt-tail 8 -ub 1024 -t 4 --min-decodes 16 --prefill any
                     --min-prefill-tokens 300 --min-kl 3e-3 --min-top1 0.95)
    set_tests_properties(ggml_tesseract_graph_gemma_tiny_shared_ub1024 PROPERTIES TIMEOUT 300
                         ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal")
    # The same checks on the real Qwen2.5-0.5B Q8_0 (SW §10.4 M7 gate item 1 on the simulator; label
    # model, registered when the GGUF is present; models/ is not in git): klcheck's 4 built-in
    # prompts x 33 tokens (128 single-token decodes), -ub 512, klcheck's criterion unchanged:
    # one launch per token (365 op records), KL ratio 0.77 at 2 x 17 tokens, 86 ms per token on the sim.
    set(_tiny_05b ${TESSERACT_ROOT}/models/qwen2.5-0.5b-instruct-q8_0.gguf)
    if (EXISTS ${_tiny_05b})
        add_test(NAME ggml_tesseract_graph_qwen05b
                 COMMAND ${_tiny_py} ${_tiny_m7} graph --klcheck $<TARGET_FILE:klcheck> --model ${_tiny_05b}
                         --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/ggml_tesseract_graph_qwen05b
                         --n-prompts 4 -n 33 --prompt-tail 1 -ub 512 -t 4 --min-decodes 128 --min-top1 0.8)
        set_tests_properties(ggml_tesseract_graph_qwen05b PROPERTIES TIMEOUT 900 LABELS model
                             ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;TSR_SIM_THREADS=4")
    endif()
endif()

# ---- the weight scale of a MUL_MAT_ID (SW-110) ---------------------------------------------------------
# llama.cpp's loader probes a weight with its scale operand (ggml_mul_mat_id_ext) and puts the scale into the weight's buffer: the tiny MoE
# Gemma 4 (16 experts, ffn_down_exps.scale) must place every ffn_down_exps in a Tesseract weight buffer, with its scale raw beside it, and
# the decode graph's MUL_MAT_ID records must carry the scale table (the debug line says "+ scale"). A refusal in the probe would put the
# experts in host memory and leave no "weight ...ffn_down_exps" line.
if (TARGET llama-completion AND TSR_FW_ELF)
    add_test(NAME ggml_tesseract_moe_scale_placement
             COMMAND sh -c "TSR_DEBUG=1 $1 -m $2 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 128 --temp 0 -n 3 -no-cnv -p hello < /dev/null > $3 2>&1 || true && \
                            [ \"$(grep -c '^\\[tesseract\\] weight  *blk\\.[0-9]*\\.ffn_down_exps\\.weight' $3)\" = 4 ] && \
                            [ \"$(grep -c '^\\[tesseract\\] raw  *blk\\.[0-9]*\\.ffn_down_exps\\.scale' $3)\" = 4 ] && \
                            [ \"$(grep -c 'MUL_MAT_ID .*+ scale' $3)\" -ge 4 ]"
                     sh $<TARGET_FILE:llama-completion> ${TSR_TINY_MODEL_DIR}/gemma4-tiny-moe-q8_0.gguf
                     ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/moe_scale_placement.log)
    set_tests_properties(ggml_tesseract_moe_scale_placement PROPERTIES TIMEOUT 120
                         ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal;TSR_SIM_TMAX=4;LLAMA_ATTN_ROT_DISABLE=1")
endif()

# The MUL_MAT_ID fold (SW-136): the tiny MoE models generate the same logits with the fold off and on, bit for bit (test_moe_fold.sh).
if (TSR_FW_ELF)
    add_test(NAME ggml_tesseract_moe_fold
             COMMAND bash ${CMAKE_CURRENT_LIST_DIR}/test_moe_fold.sh $<TARGET_FILE:klcheck> ${TSR_TINY_MODEL_DIR}
                     ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/moe_fold)
    set_tests_properties(ggml_tesseract_moe_fold PROPERTIES TIMEOUT 900)
endif()

# ---- the profile report (sw/tools/prof, docs/prof-dbg.md "The profile report") ----------------------
# TSR_DUMP_PLAN on a tiny MoE model and a tiny dense Gemma 4 on the simulator: the dump's files, the same generated text as
# without it, prof_report.py's report.html / trace.perfetto.json / summary.json and the rules of the page. The ideal MVM
# cycles are checked on the plain simulator and on the card image's (TSR_SIM_CARD=k4dual) with the dual weight stream on and
# off (TSR_MVM_DUAL=0): the rule, the simulated run time of every MVM op, meta.json's mvm_dual and the E and F of the utilization split.
if (TARGET llama-completion AND TSR_FW_ELF)
    foreach (_prof_case "qwen3moe_tiny|qwen3moe-tiny-q8_0.gguf" "gemma_tiny|gemma4-tiny-q8_0.gguf")
        string(REPLACE "|" ";" _f "${_prof_case}")
        list(GET _f 0 _pname)
        list(GET _f 1 _pmodel)
        add_test(NAME tools_prof_report_${_pname}
                 COMMAND ${_tiny_py} ${TESSERACT_ROOT}/sw/tools/prof/test_prof_report.py --build-dir ${CMAKE_BINARY_DIR}
                         --model ${TSR_TINY_MODEL_DIR}/${_pmodel} --out-dir ${CMAKE_BINARY_DIR}/sw/tools/prof/${_pname} --fw ${TSR_FW_ELF})
        set_tests_properties(tools_prof_report_${_pname} PROPERTIES TIMEOUT 300)
    endforeach()
endif()

# ---- llama-server on the device (tests/server_smoke.py) ---------------------------------------------
# Two llama-server processes on the tiny Qwen2 model, the device (sim) and the CPU, with the M7 settings
# and 2 slots (--kv-unified, one KV stream: SW §8 R10): /health, /v1/models, a chat completion, the same
# chat streamed (SSE), a completion, 2 concurrent chats at temperature 0 and the first chat again, which
# the server restores from its RAM prompt cache (the KV state read back from and written to the device).
# Every text must equal the CPU's, both servers must exit 0 on SIGINT, and the device's TSR_STATS must
# show one launch per graph_compute. About 2 s; Python standard library only. The script's own time
# limits add up to 105 s, below the ctest TIMEOUT, so a hang ends in a FAIL line, not in a ctest kill.
if (TARGET llama-server)
    add_test(NAME ggml_tesseract_server_tiny
             COMMAND ${_tiny_py} ${CMAKE_CURRENT_LIST_DIR}/server_smoke.py --server $<TARGET_FILE:llama-server>
                     --model ${TSR_TINY_MODEL_DIR}/qwen2-tiny-q8_0.gguf
                     --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/ggml_tesseract_server_tiny)
    set_tests_properties(ggml_tesseract_server_tiny PROPERTIES TIMEOUT 120
                         ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal")
    # one slot with a unified cache: the same checks, and the kv_rows attention of llama.cpp b13085 refused
    add_test(NAME ggml_tesseract_server_tiny_kvu
             COMMAND ${_tiny_py} ${CMAKE_CURRENT_LIST_DIR}/server_smoke.py --server $<TARGET_FILE:llama-server>
                     --model ${TSR_TINY_MODEL_DIR}/qwen2-tiny-q8_0.gguf --np 1 --kvu
                     --out-dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/ggml_tesseract_server_tiny_kvu)
    set_tests_properties(ggml_tesseract_server_tiny_kvu PROPERTIES TIMEOUT 120
                         ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal")
endif()

# ---- test-backend-ops, one ctest per M7 op filter -------------------------------------------------
if (TARGET test-backend-ops)
    set(_tbo_dir ${CMAKE_BINARY_DIR}/sw/ggml-tesseract/backend_ops)
    file(MAKE_DIRECTORY ${_tbo_dir})
    # test-backend-ops -o value | MIN_RUN | -p value (none: "-")
    set(_tbo_cases
        "ADD|1|-" "MUL|1|-" "RMS_NORM|1|-" "SWIGLU|1|-" "GEGLU|1|-" "ROPE|1|-" "GET_ROWS|1|-"
        "CPY|1|-" "CONT|1|-" "TANH|1|-" "GELU|1|-"
        # the CONCAT of the conv window is accepted only on a recurrent state cache (cache_r_l<N>): the "GDN conv_input"
        # cases of the test (a plain leaf of 3 columns) must stay unsupported, and 1 case (rows of 64 bytes) runs
        "CONCAT|1|-"
        # every SCALE / SOFTCAP case of the pinned test-backend-ops has rows of 10 or 100 f32: not
        # 64-byte rows (SW §9.3), so none is supported; the tiny Gemma graph runs both on the device
        "SCALE|0|-" "SOFTCAP|0|-"
        # fused / multi-node cases of the builder (SW §9.3 pass 3)
        "RMS_NORM_MUL_ADD|1|-" "ADD_RMS_NORM|1|-" "ADD_ADD|1|-" "MUL_MAT_ADD|1|-" "RMS_NORM_MUL_ROPE|1|-"
        # KV-cache ops: test-backend-ops' tensors are not KV-cache tensors (unsupported by design);
        # FLASH_ATTN_EXT limited to q8_0 K / V (5,343 cases otherwise, all refused for their types)
        "SET_ROWS|0|-" "ROPE_SET_ROWS|0|-" "FLASH_ATTN_EXT|0|type_K=q8_0,type_V=q8_0")
    foreach (_case ${_tbo_cases})
        string(REPLACE "|" ";" _f "${_case}")
        list(GET _f 0 _op)
        list(GET _f 1 _min)
        list(GET _f 2 _p)
        string(TOLOWER "${_op}" _lop)
        set(_args --test-backend-ops $<TARGET_FILE:test-backend-ops> --op ${_op} --min-run ${_min}
                  --list ${_tbo_dir}/${_lop}.unsupported.txt)
        if (NOT _p STREQUAL "-")
            list(APPEND _args --params ${_p})
        endif()
        add_test(NAME ggml_tesseract_backend_ops_${_lop} COMMAND ${_tiny_py} ${CMAKE_CURRENT_LIST_DIR}/m7_tests.py ops ${_args})
        set_tests_properties(ggml_tesseract_backend_ops_${_lop} PROPERTIES TIMEOUT 600 ENVIRONMENT "TSR_DEVICE=sim;TSR_SIM_RACE=fatal")
    endforeach()
endif()
