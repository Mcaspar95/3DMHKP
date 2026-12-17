CC ?= cc
CFLAGS ?= -O3 -std=c99 -Wall -Wextra -Werror -ffp-contract=off
SOURCES = src/anchor_sa.c src/state.h src/repair_core.h src/exchange.h src/incremental.h src/projections.h src/planar.h src/schedule.h
anchor_sa: $(SOURCES)
	$(CC) $(CFLAGS) src/anchor_sa.c -lm -o $@
# Host-tuned binary. Keep it separate from the portable build.
anchor_native: $(SOURCES)
	$(CC) $(CFLAGS) $(if $(filter x86_64,$(shell uname -m)),-march=native,) src/anchor_sa.c -lm -o $@
clean:
	rm -f anchor_sa anchor_native
.PHONY: clean
