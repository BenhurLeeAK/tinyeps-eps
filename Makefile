CC      ?= gcc
CFLAGS  ?= -O2 -std=c99 -Wall -Wextra -Wpedantic
BUILD   := build

.PHONY: all test results experiments clean

all: $(BUILD)/test_host $(BUILD)/te_host_sim

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/test_host: test/test_host.c core/tinyeps.c core/tinyeps.h core/model_params.h | $(BUILD)
	$(CC) $(CFLAGS) test/test_host.c core/tinyeps.c -o $@ -lm

$(BUILD)/te_host_sim: test/host_sim.c core/te_link.c core/te_link.h core/tinyeps.c core/tinyeps.h core/model_params.h | $(BUILD)
	$(CC) $(CFLAGS) -D_POSIX_C_SOURCE=199309L test/host_sim.c core/te_link.c core/tinyeps.c -o $@ -lm

test: all
	./$(BUILD)/test_host results

# regenerate everything on simulated data (needs numpy, scikit-learn, matplotlib)
results:
	cd python && python3 train_eval.py && python3 export_c.py

# extra experiments (baselines, ablations, sensitivity, out-of-distribution faults) -> results/exp_*
experiments:
	cd python && python3 exp_baselines.py && python3 exp_ablations.py && python3 exp_sensitivity.py && python3 exp_ood_faults.py

clean:
	rm -rf $(BUILD)
