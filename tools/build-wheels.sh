#!/bin/sh
# Builds the wheels of the committed source (HEAD) into dist/.
#   tools/build-wheels.sh                   Linux x86_64 and aarch64, glibc and musl (needs maturin and ziglang)
#   MAC=user@host tools/build-wheels.sh     also macOS arm64 and x86_64, built on that Mac over ssh
#   WIN=user@host tools/build-wheels.sh     also Windows x86_64, built on that machine over ssh (cmd shell, MSVC)
# The remote machines need Rust and Python (WIN_PYTHON=path\to\python.exe if "python" is not it).
# SSH_OPTS passes options to ssh and scp. Publish with: twine upload dist/*.whl
set -eu
cd "$(dirname "$0")/.."
root=$PWD
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
rm -rf dist
mkdir dist
git archive --format=tar.gz -o "$tmp/src.tar.gz" HEAD
mkdir "$tmp/src"
tar -xzf "$tmp/src.tar.gz" -C "$tmp/src"

# no paths of this machine in the binaries
export RUSTFLAGS="--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo --remap-path-prefix=$tmp/src=."
for target in x86_64 aarch64; do
    rustup target add $target-unknown-linux-gnu $target-unknown-linux-musl
    for libc in gnu:manylinux2014 musl:musllinux_1_2; do
        (cd "$tmp/src" && CARGO_TARGET_DIR="$root/target/wheels" maturin build --release --zig \
            --target $target-unknown-linux-${libc%:*} --compatibility ${libc#*:} -o "$root/dist")
    done
done

if [ -n "${MAC:-}" ]; then
    scp -q ${SSH_OPTS:-} "$tmp/src.tar.gz" "$MAC:ftasr-src.tar.gz"
    ssh ${SSH_OPTS:-} "$MAC" 'set -e
        export PATH="$HOME/.cargo/bin:$PATH"
        rm -rf ftasr-build && mkdir ftasr-build && tar -xzf ftasr-src.tar.gz -C ftasr-build && cd ftasr-build
        python3 -m venv venv && ./venv/bin/pip install -q maturin
        export RUSTFLAGS="--remap-path-prefix=$HOME/.cargo=/cargo --remap-path-prefix=$PWD=."
        rustup target add aarch64-apple-darwin x86_64-apple-darwin
        MACOSX_DEPLOYMENT_TARGET=11.0 ./venv/bin/maturin build --release --target aarch64-apple-darwin -o dist
        MACOSX_DEPLOYMENT_TARGET=10.12 ./venv/bin/maturin build --release --target x86_64-apple-darwin -o dist'
    scp -q ${SSH_OPTS:-} "$MAC:ftasr-build/dist/*.whl" dist/
fi

if [ -n "${WIN:-}" ]; then
    scp -q ${SSH_OPTS:-} "$tmp/src.tar.gz" "$WIN:ftasr-src.tar.gz"
    py=${WIN_PYTHON:-python}
    ssh ${SSH_OPTS:-} "$WIN" "(if exist ftasr-build rmdir /s /q ftasr-build) && mkdir ftasr-build && tar -xzf ftasr-src.tar.gz -C ftasr-build && cd ftasr-build && $py -m venv venv && venv\\Scripts\\pip install -q maturin && set RUSTUP_TOOLCHAIN=stable-x86_64-pc-windows-msvc&& set \"RUSTFLAGS=--remap-path-prefix=%USERPROFILE%\\.cargo=/cargo --remap-path-prefix=%USERPROFILE%\\ftasr-build=.\" && venv\\Scripts\\maturin build --release -o dist"
    scp -q ${SSH_OPTS:-} "$WIN:ftasr-build/dist/*.whl" dist/
fi
ls -l dist
