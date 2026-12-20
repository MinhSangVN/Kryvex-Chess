# Kryvex Chess Engine Makefile

CARGO ?= cargo
RUSTFLAGS_NATIVE ?= -C target-cpu=native

.PHONY: build build-native debug test perft bench clean

build:
	$(CARGO) build --release

build-native:
	RUSTFLAGS="$(RUSTFLAGS_NATIVE)" $(CARGO) build --release

debug:
	$(CARGO) build

test:
	$(CARGO) test --release

bench: build-native
	./target/release/kryvex bench

perft: build-native
	./target/release/kryvex perft 6

clean:
	$(CARGO) clean
