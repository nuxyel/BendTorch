# BendTorch: setup and verification shortcuts. Run `make setup` and `make data` once, then `make check`.
export BEND_NO_TELEMETRY := 1
export PATH := $(HOME)/.bend/bin:$(HOME)/.elan/bin:$(PATH)
PY := reference/.venv/bin/python
DEMOS := mlp_test init_test init_lanes_test ops_test mnist tiny_llama tiny_rt tensor_test imap_check fast_test gpu_test gpu_layers_test depth_check smol_block infra_test dtype_test tiny_mixed reader_test safetensors_test tiny_bf16opt loop_test fullattn_test fullattn_lane cfg_test convtranspose1d_probe conv1d_probe conv2d_probe conv2dnb_probe maxpool_probe im2col_probe counter_walk_test tile_probe rope2d_probe adaln_probe instancenorm_probe adain_probe accum_test accum_lanes triangle_probe bench_matmul save_test bench_layers bench_conv2d gradcheck
# torch/load.bend's defs that reach the foreign binary reader (bend-ml-binary-read@0.2.0.1): the list may change only on purpose
LOAD_DEFS := read_go read_sized read read_f32_at read_bf16_at size weights train_read train St.read St.then St.fill tensors_from tensors piece safetensors
# torch/gpu.bend's defs that rely on bend-ml-tensor-gpu's @unsafe Array.fork (its leaves do not: they are plain Bend)
GPU_DEFS := lin_fwd lin_b2 lin_bwd Mat.dup Mat.sum2 silu_f silu_b SiLU gelue_f gelue_b GELUErf mul2_f mul2_b Mul2 add2_f Add2 Residual opt_mat mat_step lin_step2 lin_step LinearF linf_bwd LinearFirstF lnb_b2 LinearNBF rms_f rms_b2 rms_b RMSNorm gn_f gn_b2 gn_b ln_step2 ln_step GroupNorm rope_go2 rope_go RoPE rope2_go2 rope2_go RoPE2d af2 af1 af0 attn_f ab3 ab2 ab1 attn_b af2_f af1_f af0_f attn_f_f ab3_f ab2_f ab1_f attn_b_f Attention FullAttention mse_go MSE emb_f2 emb_f emb_b2 emb_bwd Embedding cx_4 cx_3 cx_2 cx_1 CrossEntropy im2col col2im conv_b2 Conv2d convnb_b2 Conv2dNB tile_fwd tile_bwd Tile mp_fwd mp_bwd MaxPool2d im2col1d_windows im2col1d col2im1d_windows col2im1d c1_fwd gc1_b3 gc1_b2 c1_bwd conv1d_b2 Conv1d ct1_expand ct1_dw ConvTranspose1dNB ConvTranspose1d Linear LinearFirst LinearNB
# a file's defs outside the proofs, as the checker lists them ("defs that depend on @unsafe: a, b"), without the hub's
# (0x<hash>/main.f): each package pins its own
OUTSIDE = sed -n 's/^defs that depend on [^:]*: //p' | tr ',' '\n' | sed 's/^ *//' | grep -E '^[A-Za-z0-9_.]+$$'
# the GPU build: bend -o builds the device program when CUDA_HOME names a CUDA toolkit
# where the toolkit is: the first candidate that holds nvrtc.h, the same file cli_build looks for
# (set CUDA_HOME to override); empty when none does, which gpu: refuses with a message instead of
# building the CPU lane and calling it the GPU
CUDA_CANDIDATES := $(HOME)/.local/cuda12 $(HOME)/.local/cuda-nvrtc $(CUDA_PATH) /usr/local/cuda /opt/cuda
CUDA_HOME ?= $(patsubst %/include/nvrtc.h,%,$(firstword $(wildcard $(addsuffix /include/nvrtc.h,$(CUDA_CANDIDATES)))))
# the libraries live in lib64 (what cli_build links first) or lib, as nix lays them: never assume one
CUDA_LIB := $(if $(wildcard $(CUDA_HOME)/lib64),$(CUDA_HOME)/lib64,$(CUDA_HOME)/lib)
# llama.bend's checkout, where scripts/smol_data.sh finds the Hugging Face checkpoints (make smol reads SmolLM2-135M's)
LLAMA_BEND ?= ../llama.bend
ST135 = $(LLAMA_BEND)/data/smollm2-135m/hf/model.safetensors
FAST_DEFS := ph_leafs ph_mat opt_mat mat_step lin_step2 lin_step map zip Mat.dup Mat.sum2 lin_fwd lin_b2 lin_bwd LinearF linf_bwd LinearFirstF lnb_b2 LinearNBF acti_f3 ActIn SiLU add2_f Add2 mul2_f2 mul2_f mul2_b2 Mul2 Residual gn_fwd gn_b2 gn_bwd ln_step2 ln_step GroupNorm attn_fwd Attention Embedding Linear LinearFirst LinearNB

.PHONY: setup data check-rts laws build check affected affected-check check-js reader bits mutate bench bench-matmul bench-layers bench-conv2d lint smol finetune smol-gen smol-gpu mutate-smol cuda-toolkit gpu mixed-long adamw16-long dw memory corpus bits-smol package own

setup:            ## install the pinned Bend and Lean if missing, create the Python venv
	scripts/setup.sh

data:             ## MNIST and Tiny Shakespeare into data/, the twins' initial weights and batches (seeded)
	scripts/mnist.sh
	scripts/tiny.sh

check-rts:        ## no Bend runtime option outside +RTS ... -RTS in any tracked file (scripts/check_rts.py, standard library only)
	$(PY) scripts/check_rts.py --self-test
	$(PY) scripts/check_rts.py

laws: check-rts   ## the proofs (LAWS.bend, PROOF.bend) by bend and again by --verdict; tests/bad_*.bend rejected with their expected error
	! grep -n -E '^[^#]*(@unsafe|\?TODO)' torch/*.bend LAWS.bend PROOF.bend demo/*.bend
	bend torch/main.bend --check-only
	bend PROOF.bend --check-only | tail -2 | head -1 | grep -qx "ALL PROOFS CHECK"
	bend PROOF.bend --verdict | tee /dev/stderr | tail -1 | grep -qx "ALL PROOFS CHECK"
	bend torch/dtype.bend --verdict | tail -1 | grep -qx "ALL PROOFS CHECK"
	test "$$(bend torch/fast.bend 2>&1 | $(OUTSIDE) | tr '\n' ' ')" = "$(FAST_DEFS) " || { echo "torch/fast.bend: its defs outside the proofs are not FAST_DEFS"; exit 1; }
	test "$$(bend torch/load.bend 2>&1 | $(OUTSIDE) | tr '\n' ' ')" = "$(LOAD_DEFS) " || { echo "torch/load.bend: its defs outside the proofs are not LOAD_DEFS"; exit 1; }
	! grep -n -E 'load.bend|bend-ml-binary-read|binary-read/' LAWS.bend PROOF.bend torch/main.bend torch/spec.bend torch/tensor.bend torch/dtype.bend torch/fast.bend torch/gpu.bend
	! grep -n 'fast.bend' LAWS.bend PROOF.bend torch/main.bend torch/spec.bend torch/tensor.bend
	test "$$(bend torch/gpu.bend 2>&1 | $(OUTSIDE) | grep -v '^fast\.' | tr '\n' ' ')" = "$(GPU_DEFS) " || { echo "torch/gpu.bend: its defs outside the proofs are not GPU_DEFS"; exit 1; }
	! grep -n -E 'gpu.bend|tensor-gpu' LAWS.bend PROOF.bend torch/main.bend torch/spec.bend torch/tensor.bend torch/fast.bend
	! grep -n 'exp_cr' LAWS.bend PROOF.bend torch/*.bend
	for f in tests/bad_*.bend; do want=$$(sed -n 's/^# expect: //p' $$f); bend $$f --check-only 2>&1 | grep -qF -- "$$want" && echo "rejected as it must be: $$f" || { echo "NOT REJECTED AS EXPECTED: $$f (wanted: $$want)"; exit 1; }; done

build: $(addprefix build-,$(DEMOS))  ## compile the test and demo programs into .scratch/

# one demo: no file is named build-<demo>, so make builds it on every run (a binary older than an import it reads
# would test old code), and once per run however many checks read it
build-%:
	@mkdir -p .scratch
	bend demo/$*.bend -o .scratch/$*

# make check's tests, one target each, so that scripts/affected.py can run those a change reads; make check runs
# them all, in this order, after building every demo
CHECKS := check-infra check-cfg check-reader check-safetensors check-save check-ops check-grads check-convtranspose1d check-conv1d check-conv2d check-conv2dnb check-maxpool2d check-im2col check-counter-walks check-triangle check-tile check-rope2d check-adaln check-instancenorm check-adain check-tensor check-imap check-mlp check-accum check-accum-lanes check-mnist check-tiny check-tiny-rt check-dtype check-tiny-mixed check-tiny-bf16opt check-block check-fast check-gpu-test check-gpu-layers check-fullattn check-fullattn-lane check-depth check-loop check-init check-init-lanes
.PHONY: $(CHECKS)

check: laws build $(CHECKS)  ## the laws, then every layer, the tensor operations, the MLP, MNIST, the tiny Llama and a SmolLM2-sized block against PyTorch

check-infra: build-infra_test
	$(PY) reference/test_infra.py .scratch/infra_test

check-init: build-init_test
	.scratch/init_test

check-init-lanes: build-init_lanes_test
	.scratch/init_lanes_test

check-cfg: build-cfg_test
	$(PY) reference/test_cfg.py .scratch/cfg_test

check-reader: build-reader_test
	$(PY) reference/test_reader.py .scratch/reader_test

check-safetensors: build-safetensors_test
	$(PY) reference/test_safetensors.py .scratch/safetensors_test

check-ops: build-ops_test
	$(PY) reference/test_ops.py .scratch/ops_test

check-convtranspose1d: build-convtranspose1d_probe
	$(PY) reference/convtranspose1d_check.py .scratch/convtranspose1d_probe
	sed 's|^import ../torch/main.bend as L$$|import ../torch/gpu.bend as L|' demo/convtranspose1d_probe.bend > .scratch/convtranspose1d_gpu.bend && grep -q '^import ../torch/gpu.bend as L$$' .scratch/convtranspose1d_gpu.bend
	bend .scratch/convtranspose1d_gpu.bend -o .scratch/convtranspose1d_gpu
	$(PY) reference/convtranspose1d_check.py .scratch/convtranspose1d_gpu +RTS --gpu off -RTS

check-conv1d: build-conv1d_probe
	$(PY) reference/conv1d_check.py .scratch/conv1d_probe

check-conv2d: build-conv2d_probe
	$(PY) reference/conv2d_check.py .scratch/conv2d_probe

check-conv2dnb: build-conv2dnb_probe
	$(PY) reference/conv2dnb_check.py .scratch/conv2dnb_probe

check-maxpool2d: build-maxpool_probe
	$(PY) reference/maxpool_check.py .scratch/maxpool_probe

check-save: build-save_test  ## the safetensors writer, loaded back by PyTorch
	$(PY) reference/save_check.py .scratch/save_test

check-grads: build-gradcheck  ## representative backward shapes against central differences
	$(PY) reference/gradcheck.py .scratch/gradcheck

check-im2col: build-im2col_probe
	$(PY) reference/im2col_check.py .scratch/im2col_probe

check-counter-walks: build-counter_walk_test
	.scratch/counter_walk_test +RTS --threads 1 -RTS
	.scratch/counter_walk_test +RTS --threads 16 -RTS

check-tile: build-tile_probe
	$(PY) reference/tile_check.py .scratch/tile_probe

check-rope2d: build-rope2d_probe
	$(PY) reference/rope2d_check.py .scratch/rope2d_probe

check-triangle: build-triangle_probe
	$(PY) reference/triangle_check.py .scratch/triangle_probe

check-adaln: build-adaln_probe
	$(PY) reference/adaln_check.py .scratch/adaln_probe

check-instancenorm: build-instancenorm_probe
	$(PY) reference/instancenorm_check.py .scratch/instancenorm_probe

check-adain: build-adain_probe
	$(PY) reference/adain_check.py .scratch/adain_probe

check-tensor: build-tensor_test
	$(PY) reference/test_tensor.py .scratch/tensor_test

check-imap: build-imap_check
	$(PY) reference/check_imap.py .scratch/imap_check

check-mlp: build-mlp_test
	$(PY) reference/test_mlp.py .scratch/mlp_test

check-accum: build-accum_test
	$(PY) reference/test_accum.py .scratch/accum_test

# gradient accumulation over the parallel and device lanes: demo/accum_lanes.bend takes its layers from torch/fast.bend;
# its copies with torch/main.bend's (the reference) and torch/gpu.bend's (on the CPU threads here, +RTS --gpu off -RTS) are made
# by changing the import line, as make gpu does for mnist
check-accum-lanes: build-accum_lanes
	sed 's|^import ../torch/fast.bend as F$$|import ../torch/main.bend as F|' demo/accum_lanes.bend > .scratch/accum_lanes_main.bend && grep -q '^import ../torch/main.bend as F$$' .scratch/accum_lanes_main.bend
	sed 's|^import ../torch/fast.bend as F$$|import ../torch/gpu.bend as F|' demo/accum_lanes.bend > .scratch/accum_lanes_gpu.bend && grep -q '^import ../torch/gpu.bend as F$$' .scratch/accum_lanes_gpu.bend
	bend .scratch/accum_lanes_main.bend -o .scratch/accum_lanes_main && .scratch/accum_lanes_main > .scratch/accum_lanes_main.txt
	bend .scratch/accum_lanes_gpu.bend -o .scratch/accum_lanes_gpu
	for t in 1 16; do .scratch/accum_lanes +RTS --threads $$t -RTS > .scratch/accum_lanes_fast.txt && $(PY) reference/accum_lanes.py --zero .scratch/accum_lanes_main.txt .scratch/accum_lanes_fast.txt && echo "accum: fast.bend's layers accumulate to main.bend's bits ($$t threads)" || { echo "accum: fast.bend's accumulation differs ($$t threads)"; exit 1; }; done
	for t in 1 16; do .scratch/accum_lanes_gpu +RTS --gpu off --threads $$t -RTS > .scratch/accum_lanes_gpu.txt && $(PY) reference/accum_lanes.py --zero .scratch/accum_lanes_main.txt .scratch/accum_lanes_gpu.txt && echo "accum: gpu.bend's layers accumulate to main.bend's bits ($$t CPU threads)" || { echo "accum: gpu.bend's accumulation differs ($$t CPU threads)"; exit 1; }; done

check-mnist: build-mnist
	$(PY) reference/test_mnist.py .scratch/mnist

check-tiny: build-tiny_llama
	$(PY) reference/test_tiny.py .scratch/tiny_llama 20

check-tiny-rt: build-tiny_rt
	$(PY) reference/test_tiny_rt.py .scratch/tiny_rt 20

check-dtype: build-dtype_test
	$(PY) reference/test_dtype.py .scratch/dtype_test

check-tiny-mixed: build-tiny_mixed build-tiny_llama
	$(PY) reference/test_tiny_mixed.py .scratch/tiny_mixed .scratch/tiny_llama 20

check-tiny-bf16opt: build-tiny_bf16opt build-tiny_llama
	$(PY) reference/test_tiny_bf16opt.py .scratch/tiny_bf16opt .scratch/tiny_llama 20

check-block: build-smol_block
	$(PY) reference/test_block.py .scratch/smol_block 4
	$(PY) reference/test_block.py .scratch/smol_block 4 135m sgd

check-fast: build-fast_test
	for t in 1 16; do test "$$(.scratch/fast_test +RTS --threads $$t -RTS | tr '\n' ' ')" = "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 " && echo "fast: torch/fast.bend's layers and optimizer step give main.bend's bits ($$t threads)" || { echo "fast: the bits differ ($$t threads)"; exit 1; }; done
	.scratch/fast_test --threads 16 > /dev/null 2>&1; test $$? = 2 && echo "fast: fast_test refuses a bare --threads 16 (a runtime option outside +RTS ... -RTS)" || { echo "fast_test accepted a bare --threads"; exit 1; }
	$(PY) scripts/rts_probe.py --min 1.8 .scratch/fast_test

check-gpu-test: build-gpu_test
	for t in 1 16; do test "$$(.scratch/gpu_test +RTS --threads $$t -RTS | tr '\n' ' ')" = "0 0 0 0 0 0 0 0 " && echo "gpu: torch/gpu.bend's layers give main.bend's bits ($$t CPU threads)" || { echo "gpu: the bits differ ($$t threads)"; exit 1; }; done

check-gpu-layers: build-gpu_layers_test
	for t in 1 16; do test "$$(.scratch/gpu_layers_test +RTS --gpu off --threads $$t -RTS | tr '\n' ' ')" = "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 " && echo "gpu: torch/gpu.bend's element-wise layers, RMSNorm, GroupNorm, RoPE, RoPE2d, attention, full attention, optimizer step, MSE, embedding, cross-entropy, Conv1d, ConvTranspose1d, Conv2d, Conv2dNB, Tile and MaxPool2d give main.bend's bits ($$t CPU threads)" || { echo "gpu: the bits differ ($$t threads)"; exit 1; }; done

check-fullattn: build-fullattn_test
	$(PY) reference/test_fullattn.py .scratch/fullattn_test

check-fullattn-lane: build-fullattn_lane
	for t in 1 16; do .scratch/fullattn_lane +RTS --gpu off --threads $$t -RTS > .scratch/fullattn_lane_$$t.txt || exit 1; test "$$(grep -c '^cpu ' .scratch/fullattn_lane_$$t.txt) $$(grep -c '^gpu ' .scratch/fullattn_lane_$$t.txt)" = "6 6" && test "$$(sed -n 's/^cpu //p' .scratch/fullattn_lane_$$t.txt)" = "$$(sed -n 's/^gpu //p' .scratch/fullattn_lane_$$t.txt)" && echo "fullattn: the device lane's dense y, P, G, dQ, dK and dV are the CPU lane's bits ($$t CPU threads)" || { echo "fullattn: the device lane's dense stages differ from the CPU lane's ($$t threads)"; exit 1; }; done

check-depth: build-depth_check
	test "$$(.scratch/depth_check)" = "0" && echo "depth: the scratch arrays' capacity is TA.cap_depth's for n = 0..4999" || { echo "depth: differs from TA.cap_depth"; exit 1; }

check-loop: build-loop_test  # demo/loop_test.bend has no output to compare: it must compile (torch/README.md's loop)

corpus:           ## release time only (M14): every layer, loss, optimizer step and tensor operation against bench/corpus/'s frozen PyTorch results (corpus-2: float64 and the sum of |terms|), 1 and 16 threads
	mkdir -p .scratch
	bend demo/corpus_test.bend -o .scratch/corpus_test
	for t in 1 16; do $(PY) reference/test_corpus.py .scratch/corpus_test bench/corpus --threads $$t > .scratch/corpus_$$t.txt; s=$$?; cat .scratch/corpus_$$t.txt; test $$s = 0 || exit $$s; done
	test "$$(grep sha256 .scratch/corpus_1.txt)" = "$$(grep sha256 .scratch/corpus_16.txt)" && echo "corpus: the same bits on 1 and 16 threads" || { echo "corpus: the bits differ between 1 and 16 threads"; exit 1; }

bits-smol:        ## SmolLM2-135M's loss and 3 AdamW steps, 1 and 16 threads, against bench/bits.txt's smol lines (needs data/smol135; ~5 GB, ~3 min)
	mkdir -p .scratch
	bend demo/smol.bend -o .scratch/smol
	scripts/bits.sh smol check

mixed-long:       ## the tiny Llama with BF16 storage, 2000 steps, against the twin's BF16 storage in float64 (M11's criterion)
	$(PY) reference/test_tiny_mixed.py .scratch/tiny_mixed .scratch/tiny_llama 2000

adamw16-long:     ## the tiny Llama with AdamW's moments in packed BF16 (T.CAdamWBF16, m and m+v), 2000 steps, against the twin with the same storage in float64 (M11's criterion)
	$(PY) reference/test_tiny_bf16opt.py .scratch/tiny_bf16opt .scratch/tiny_llama 2000

dw:               ## the double-word accumulator against an exact sum, and its cost (one thread on CPU 3)
	taskset -c 3 $(PY) reference/test_dtype.py .scratch/dtype_test dw 1048576 200 4000

memory:           ## SmolLM2's training state under each storage choice (arithmetic)
	$(PY) reference/smol_memory.py 1.7b

cuda-toolkit:     ## refuse the GPU lane when no CUDA toolkit is found
	@test -f "$(CUDA_HOME)/include/nvrtc.h" && test -d "$(CUDA_LIB)" || { echo "cuda-toolkit: no CUDA toolkit: $(CUDA_HOME)/include/nvrtc.h or $(CUDA_LIB) is missing"; echo "cuda-toolkit: set CUDA_HOME (candidates: $(CUDA_CANDIDATES)); without a toolkit the build is CPU-only and the gate would pass on it"; exit 1; }

.PHONY: gpu-convtranspose1d
gpu-convtranspose1d: cuda-toolkit
	mkdir -p .scratch
	sed 's|^import ../torch/main.bend as L$$|import ../torch/gpu.bend as L|' demo/convtranspose1d_probe.bend > .scratch/convtranspose1d_cuda.bend && grep -q '^import ../torch/gpu.bend as L$$' .scratch/convtranspose1d_cuda.bend
	CUDA_HOME=$(CUDA_HOME) LD_LIBRARY_PATH=$(CUDA_LIB) bend .scratch/convtranspose1d_cuda.bend -o .scratch/convtranspose1d_cuda
	ldd .scratch/convtranspose1d_cuda | grep -q libnvrtc
	LD_LIBRARY_PATH=$(CUDA_LIB) $(PY) reference/convtranspose1d_check.py .scratch/convtranspose1d_cuda +RTS --gpu on -RTS
	# Compare the serialized F32 bit patterns directly, not just each lane against the oracle's tolerance.
	env -u CUDA_HOME bend demo/convtranspose1d_probe.bend -o .scratch/convtranspose1d_host
	.scratch/convtranspose1d_host +RTS --gpu off -RTS > .scratch/convtranspose1d_host.words
	LD_LIBRARY_PATH=$(CUDA_LIB) .scratch/convtranspose1d_cuda +RTS --gpu on -RTS > .scratch/convtranspose1d_cuda.words
	cmp .scratch/convtranspose1d_host.words .scratch/convtranspose1d_cuda.words && echo "ConvTranspose1d: CPU and forced CUDA give identical F32 bits"

gpu: gpu-convtranspose1d  ## torch/gpu.bend on the GPU (needs a CUDA toolkit in CUDA_HOME): its bits, gradient accumulation over its layers, then MNIST, the tiny Llama and the SmolLM2-sized block on the GPU against PyTorch
	mkdir -p .scratch
	CUDA_HOME=$(CUDA_HOME) LD_LIBRARY_PATH=$(CUDA_LIB) bend demo/gpu_test.bend -o .scratch/gpu_test_cuda
	ldd .scratch/gpu_test_cuda | grep -q libnvrtc && echo "gpu: the test binary links libnvrtc" || { echo "gpu: gpu_test_cuda does not link libnvrtc; the build is CPU-only"; exit 1; }
	test "$$(LD_LIBRARY_PATH=$(CUDA_LIB) .scratch/gpu_test_cuda | tr '\n' ' ')" = "0 0 0 0 0 0 0 0 " && echo "gpu: torch/gpu.bend's layers give main.bend's bits on the GPU" || { echo "gpu: the bits differ on the GPU"; exit 1; }
	CUDA_HOME=$(CUDA_HOME) LD_LIBRARY_PATH=$(CUDA_LIB) bend demo/gpu_layers_test.bend -o .scratch/gpu_layers_test_cuda
	for k in 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26; do LD_LIBRARY_PATH=$(CUDA_LIB) .scratch/gpu_layers_test_cuda $$k || exit 1; done | tr '\n' ' ' | tee .scratch/gpu_layers.txt; echo
	set -- $$(cat .scratch/gpu_layers.txt); test "$$1" -le 4 && test "$${12}" -le 4 && test "$$2 $$3 $$4 $$5 $$7 $$8 $$9 $${10} $${11} $${14} $${17} $${18} $${20} $${21} $${22} $${23} $${24} $${25} $${26} $${27}" = "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0" && echo "gpu: the same bits on the GPU (GELUErf's y and its erf, Tile, RoPE2d, Conv1d, ConvTranspose1d, Conv2dNB and MaxPool2d included), but SiLU ($$1 ulps), cross-entropy ($${12}), attention ($$6 ulps, at small sizes $${13}, full $${15} and full at small sizes $${16}) and GELUErf's dx ($${19}), with no bound (see the next check), through CUDA's float exp" || { echo "gpu: the layers differ on the GPU beyond CUDA's exp"; exit 1; }
	CUDA_HOME=$(CUDA_HOME) scripts/gpu_expcr.sh | tee .scratch/gpu_expcr.txt
	test "$$(tail -1 .scratch/gpu_expcr.txt)" = "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 " && echo "gpu: with exp_cr (the host's exp bits) in place of F32.exp, every case gives main.bend's bits on the device: the device code is exact but for CUDA's exp" || { echo "gpu: with exp_cr the device still differs from main.bend"; exit 1; }
	sed 's|^import ../torch/fast.bend as F$$|import ../torch/main.bend as F|' demo/accum_lanes.bend > .scratch/accum_lanes_main.bend && grep -q '^import ../torch/main.bend as F$$' .scratch/accum_lanes_main.bend
	sed 's|^import ../torch/fast.bend as F$$|import ../torch/gpu.bend as F|' demo/accum_lanes.bend > .scratch/accum_lanes_gpu.bend && grep -q '^import ../torch/gpu.bend as F$$' .scratch/accum_lanes_gpu.bend
	bend .scratch/accum_lanes_main.bend -o .scratch/accum_lanes_main && .scratch/accum_lanes_main > .scratch/accum_lanes_main.txt
	CUDA_HOME=$(CUDA_HOME) LD_LIBRARY_PATH=$(CUDA_LIB) bend .scratch/accum_lanes_gpu.bend -o .scratch/accum_lanes_gpu_cuda
	for m in 0 1 2 3 4; do for r in 0 1 2 3; do LD_LIBRARY_PATH=$(CUDA_LIB) .scratch/accum_lanes_gpu_cuda $$m $$r || exit 1; done; done > .scratch/accum_lanes_cuda.txt
	$(PY) reference/accum_lanes.py --device .scratch/accum_lanes_main.txt .scratch/accum_lanes_cuda.txt > .scratch/accum_lanes_dev.txt
	set -- $$(cat .scratch/accum_lanes_dev.txt); echo "gpu: gradient accumulation over gpu.bend's layers on the GPU: k = 1 is Train.step ($$6 ulps), lin $$1 ulps (no exp), and through CUDA's float exp, with no bound (see the next check): mlp $$2, attn $$3, gn $$4, emb $$5"
	CUDA_HOME=$(CUDA_HOME) scripts/gpu_expcr.sh accum | tee .scratch/gpu_expcr_accum.txt
	test "$$(tail -1 .scratch/gpu_expcr_accum.txt)" = "0 0 0 0 0 0" && echo "gpu: with exp_cr, gradient accumulation over gpu.bend's layers gives main.bend's bits on the device" || { echo "gpu: with exp_cr the accumulation still differs from main.bend"; exit 1; }
	for d in mnist tiny_llama smol_block; do sed 's|^import ../torch/fast.bend as F$$|import ../torch/gpu.bend as F|' demo/$$d.bend > .scratch/$${d}_gpu.bend && grep -q 'torch/gpu.bend' .scratch/$${d}_gpu.bend && CUDA_HOME=$(CUDA_HOME) LD_LIBRARY_PATH=$(CUDA_LIB) bend .scratch/$${d}_gpu.bend -o .scratch/$${d}_gpu || exit 1; done
	LD_LIBRARY_PATH=$(CUDA_LIB) $(PY) reference/test_mnist.py .scratch/mnist_gpu
	LD_LIBRARY_PATH=$(CUDA_LIB) $(PY) reference/test_tiny.py .scratch/tiny_llama_gpu 20
	LD_LIBRARY_PATH=$(CUDA_LIB) $(PY) reference/test_block.py .scratch/smol_block_gpu 4
	LD_LIBRARY_PATH=$(CUDA_LIB) scripts/bits.sh gpu

reader:           ## the weights reader: offsets past 4 GiB (a sparse 8 GiB file in .scratch/reader/) and BF16 files, C lane; MODEL= a BF16 safetensors file adds two of its tensors
	mkdir -p .scratch
	bend demo/reader_test.bend -o .scratch/reader_test
	$(PY) reference/test_reader.py .scratch/reader_test $(if $(MODEL),--model $(MODEL))

check-js:         ## the test programs compiled to JavaScript and run with Bun, against the same oracles; their outputs against bench/bits.txt
	scripts/check_js.sh

bits: build-tiny_llama build-mnist build-mlp_test build-tiny_rt  ## the exact outputs of the Llama (training, generation) and MNIST, 1 and 16 threads, against bench/bits.txt
	scripts/bits.sh check
	scripts/bits.sh rt

mutate:           ## break the code and the specification on purpose; every mutant must be caught (scripts/mutate.py; ONLY=<file of names> runs those)
	$(PY) scripts/mutate.py $(if $(ONLY),--only $(ONLY))

affected:         ## what a change needs and why: the targets and mutants CI runs for it, and the local gates (scripts/affected.py; BASE=origin/devel)
	python3 scripts/affected.py show $(BASE)

affected-check:   ## the selection's own tests: each mutant's gate is seen to read its file, each gate is a target's test, a negative control
	python3 scripts/affected.py self-check

bench-layers: build-bench_layers  ## the norm and attention forward matrix against PyTorch
	$(PY) reference/bench_layers.py .scratch/bench_layers

bench-matmul: build-bench_matmul  ## the matmul size/split-depth matrix against PyTorch
	$(PY) reference/bench_matmul.py .scratch/bench_matmul

bench-conv2d: build-bench_conv2d  ## the Conv2d par/thread matrix against PyTorch
	$(PY) reference/bench_conv2d.py .scratch/bench_conv2d

bench:            ## MNIST epoch and tiny-Llama step times, Bend against PyTorch, on 1 and 16 threads (scripts/bench.sh)
	scripts/bench.sh

smol:             ## SmolLM2-135M and 360M against their twins (scripts/smol_data.sh 135m and 360m first; ~13 GB at 360M)
	mkdir -p .scratch
	bend demo/smol.bend -o .scratch/smol
	sed 's|^  T.CAdamW{0.0001, 0.9, 0.999, 0.00000001, 0.01, 0.1, 0.001}$$|  T.CSGD{0.01}|' demo/smol.bend > .scratch/smol_sgd.bend && grep -q 'T.CSGD{0.01}' .scratch/smol_sgd.bend && bend .scratch/smol_sgd.bend -o .scratch/smol_sgd
	scripts/smol.sh 360m && bend .scratch/smol_360m.bend -o .scratch/smol_360m
	sed 's|^  T.CAdamW{0.0001, 0.9, 0.999, 0.00000001, 0.01, 0.1, 0.001}$$|  T.CSGD{0.01}|' .scratch/smol_360m.bend > .scratch/smol_360m_sgd.bend && grep -q 'T.CSGD{0.01}' .scratch/smol_360m_sgd.bend && bend .scratch/smol_360m_sgd.bend -o .scratch/smol_360m_sgd
	$(PY) reference/test_smol.py .scratch/smol 135m .scratch/smol_sgd
	$(PY) reference/test_smol.py .scratch/smol_360m 360m .scratch/smol_360m_sgd
	bend demo/reader_test.bend -o .scratch/reader_test && bend demo/safetensors_test.bend -o .scratch/safetensors_test
	$(PY) reference/test_safetensors.py .scratch/safetensors_test --model $(ST135) --init data/smol135/init.bin --reader .scratch/reader_test
	test "$$(.scratch/smol +RTS --threads 16 -RTS loss $(ST135) | sed -E '/^train_ms /d' | sha256sum | cut -c1-16)" = "$$(sed -n 's/^smol loss, threads 16: //p' bench/bits.txt)" && echo "smol: the loss with the weights from model.safetensors, read piece by piece, is bench/bits.txt's (init.bin's)" || { echo "smol: the loss from model.safetensors differs"; exit 1; }
	test "$$(.scratch/smol +RTS --threads 16 -RTS train 2 $(ST135) | sed -E '/^train_ms /d' | sha256sum)" = "$$(.scratch/smol +RTS --threads 16 -RTS train 2 | sed -E '/^train_ms /d' | sha256sum)" && echo "smol: 2 AdamW steps from model.safetensors give the bits of 2 steps from init.bin" || { echo "smol: training from model.safetensors differs from init.bin"; exit 1; }

finetune:         ## 400 steps of SmolLM2-135M on Tiny Shakespeare in Bend and the twin (float32, float64): the held-out loss (~1 h)
	mkdir -p .scratch
	bend demo/smol.bend -o .scratch/smol
	.scratch/smol +RTS --threads 16 -RTS finetune 400 50 > .scratch/finetune_bend.txt
	THREADS=16 $(PY) reference/smol_ref.py finetune 400 50 > .scratch/finetune_torch32.txt
	THREADS=16 $(PY) reference/smol_ref.py finetune64 400 50 > .scratch/finetune_torch64.txt
	$(PY) reference/check_finetune.py .scratch/finetune_bend.txt .scratch/finetune_torch32.txt .scratch/finetune_torch64.txt

smol-gpu: cuda-toolkit  ## SmolLM2-135M with torch/gpu.bend's layers (the import line switched) on the GPU, against its twin as make smol (~5 GB)
	mkdir -p .scratch
	sed 's|^import ../torch/fast.bend as F$$|import ../torch/gpu.bend as F|' demo/smol.bend > .scratch/smol_gpu.bend && grep -q 'torch/gpu.bend' .scratch/smol_gpu.bend && CUDA_HOME=$(CUDA_HOME) LD_LIBRARY_PATH=$(CUDA_LIB) bend .scratch/smol_gpu.bend -o .scratch/smol_gpu
	LD_LIBRARY_PATH=$(CUDA_LIB) $(PY) reference/test_smol.py .scratch/smol_gpu 135m

smol-gen:         ## SmolLM2-135M continues a prompt: greedy against the twin, then drawn with a seed; both again with the key/value cache (WEIGHTS= a finetune <out> file; N=60)
	mkdir -p .scratch
	scripts/smol_gen.sh $(or $(WEIGHTS),data/smol135/init.bin) $(or $(N),60)

own:              ## the tiny Llama on your own text: make own TEXT=file.txt [STEPS=2000] [PROMPT="at least 16 characters"]
	@test -n "$(TEXT)" || { echo "usage: make own TEXT=file.txt [STEPS=2000] [PROMPT=...]"; exit 2; }
	mkdir -p .scratch
	test .scratch/tiny_llama -nt demo/tiny_llama.bend || bend demo/tiny_llama.bend -o .scratch/tiny_llama
	$(PY) scripts/own_text.py "$(TEXT)" --steps $(or $(STEPS),2000) $(if $(PROMPT),--prompt "$(PROMPT)")

mutate-smol:      ## mutants against make smol's test, in a worktree (scripts/mutate_smol.py; ~30 min)
	$(PY) scripts/mutate_smol.py

package:          ## the four BendHub packages into build/packages/, checked and tested over local copies; publishes nothing (CORE=<hub name> VERSION=<a.b.c.d>)
	@test -n "$(CORE)" && test -n "$(VERSION)" || { echo "make package CORE=<the core's hub name> VERSION=<a.b.c.d>"; exit 2; }
	scripts/package.sh $(CORE) $(VERSION)

lint:             ## bend-lint's performance rules over the Bend code: a report, not a gate; measure a finding before taking it
	bunx bend-lint --jobs max
