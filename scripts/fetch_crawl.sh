#!/usr/bin/env bash
# Fetch and decrypt crawl run N into data/runN/. Needs the private key.
# Usage: scripts/fetch_crawl.sh N path/to/crawl_key.pem
set -euo pipefail
n="$1"; key="$2"
dir="data/run$n"
mkdir -p "$dir"
git fetch -q origin "refs/heads/crawl-data-run$n:refs/remotes/origin/crawl-data-run$n"
git archive "origin/crawl-data-run$n" | tar -x -C "$dir"
openssl pkeyutl -decrypt -inkey "$key" -pkeyopt rsa_padding_mode:oaep -pkeyopt rsa_oaep_md:sha256 -in "$dir/key.bin.enc" -out "$dir/key.bin"
cat "$dir"/data.tgz.enc.part-* | openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass "file:$dir/key.bin" | tar xz -C "$dir"
rm -f "$dir/key.bin" "$dir"/data.tgz.enc.part-*
ls -la "$dir"
