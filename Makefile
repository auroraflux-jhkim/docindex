.PHONY: install test clean

install:
	cargo install --path .

test:
	cargo test

clean:
	cargo clean
