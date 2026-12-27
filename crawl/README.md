# Crawl runs

Editing `request.json` on `main` starts the `crawl` workflow on GitHub Actions.

The crawled pages belong to their authors, and this repository is public, so the
job encrypts them before saving: a fresh AES-256 key encrypts the archive, and
the key itself is encrypted to `data_pub.pem` (RSA-OAEP). Only the holder of the
matching private key can decrypt a `crawl-data-run<N>` branch. Each branch also
carries `stats.json` and the crawl log in the clear.

Decrypt locally with `scripts/fetch_crawl.sh N KEY.pem`.
