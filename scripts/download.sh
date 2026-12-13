#!/bin/bash
# Fetch every public artifact this environment needs (idempotent: files that
# already exist and match their checksum are kept).
#
#   data/downloads/cifar-10-batches-py/   CIFAR-10 training batches (training data)
#   eval/test/assets/test_batch           CIFAR-10 test batch (hidden-test reference set)
#   data/downloads/pt_inception-2015-12-05-6726825d.pth   FID Inception weights
#
# The pre-trained backbone (data/pretrained/dit_cifar10_ema.pt) is committed
# to the repository; scripts/pretrain_backbone.sh rebuilds it from scratch.
#
# Estimated download: ~0.27 GB (CIFAR-10 tarball 163 MB, Inception 92 MB)
# Disk after extraction: ~0.28 GB

set -euo pipefail
cd "$(dirname "$0")/.."

CIFAR_URL=https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
CIFAR_MD5=c58f30108f718f92721af3b95e74349a
INCEPTION_URL=https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth
INCEPTION_SHA256=6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2

CIFAR_DIR=data/downloads/cifar-10-batches-py
TEST_BATCH=eval/test/assets/test_batch
mkdir -p "$CIFAR_DIR" eval/test/assets

declare -A SHA=(
  [data_batch_1]=54636561a3ce25bd3e19253c6b0d8538147b0ae398331ac4a2d86c6d987368cd
  [data_batch_2]=766b2cef9fbc745cf056b3152224f7cf77163b330ea9a15f9392beb8b89bc5a8
  [data_batch_3]=0f00d98ebfb30b3ec0ad19f9756dc2630b89003e10525f5e148445e82aa6a1f9
  [data_batch_4]=3f7bb240661948b8f4d53e36ec720d8306f5668bd0071dcb4e6c947f78e9682b
  [data_batch_5]=d91802434d8376bbaeeadf58a737e3a1b12ac839077e931237e0dcd43adcb154
  [batches.meta]=f962466ef690d46b226450fb9aadc74ba4bc64a76aa526b5827fe4bc5c7125cb
)
TEST_SHA256=f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831

ok() { [ -s "$1" ] && [ "$(sha256sum "$1" | cut -d' ' -f1)" = "$2" ]; }

need=0
for f in "${!SHA[@]}"; do ok "$CIFAR_DIR/$f" "${SHA[$f]}" || need=1; done
ok "$TEST_BATCH" "$TEST_SHA256" || need=1
if [ "$need" = 1 ]; then
  tmp=$(mktemp -d)
  echo "Downloading CIFAR-10 ..."
  curl -fL --retry 3 -o "$tmp/cifar-10-python.tar.gz" "$CIFAR_URL"
  echo "$CIFAR_MD5  $tmp/cifar-10-python.tar.gz" | md5sum -c -
  tar -xzf "$tmp/cifar-10-python.tar.gz" -C "$tmp"
  for f in "${!SHA[@]}"; do
    ok "$CIFAR_DIR/$f" "${SHA[$f]}" || { rm -f "$CIFAR_DIR/$f"; cp "$tmp/cifar-10-batches-py/$f" "$CIFAR_DIR/$f"; }
  done
  ok "$TEST_BATCH" "$TEST_SHA256" || { rm -f "$TEST_BATCH"; cp "$tmp/cifar-10-batches-py/test_batch" "$TEST_BATCH"; }
  rm -rf "$tmp"
fi
for f in "${!SHA[@]}"; do ok "$CIFAR_DIR/$f" "${SHA[$f]}" || { echo "checksum mismatch: $CIFAR_DIR/$f" >&2; exit 1; }; done
ok "$TEST_BATCH" "$TEST_SHA256" || { echo "checksum mismatch: $TEST_BATCH" >&2; exit 1; }

INC=data/downloads/pt_inception-2015-12-05-6726825d.pth
if ! ok "$INC" "$INCEPTION_SHA256"; then
  echo "Downloading FID Inception weights ..."
  rm -f "$INC"
  curl -fL --retry 3 -o "$INC" "$INCEPTION_URL"
  ok "$INC" "$INCEPTION_SHA256" || { echo "checksum mismatch: $INC" >&2; exit 1; }
fi
echo "All downloads present."
