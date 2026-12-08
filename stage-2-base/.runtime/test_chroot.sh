set -euo pipefail
ROOT="$PWD/.runtime/lab-root"
rm -rf "$ROOT"
mkdir -p "$ROOT"/{usr,lib,lib64,etc,dev,tmp,work,out,yolo1}
mkdir -p "$ROOT/etc/ld.so.conf.d"
touch "$ROOT/etc/ld.so.cache" "$ROOT/etc/ld.so.conf" "$ROOT/etc/passwd" "$ROOT/etc/group"
mount --bind /usr "$ROOT/usr"
mount --bind /lib "$ROOT/lib"
mount --bind /lib64 "$ROOT/lib64"
mount --bind /etc/ld.so.cache "$ROOT/etc/ld.so.cache"
mount --bind /etc/ld.so.conf "$ROOT/etc/ld.so.conf"
mount --bind /etc/ld.so.conf.d "$ROOT/etc/ld.so.conf.d"
mount --bind /etc/passwd "$ROOT/etc/passwd"
mount --bind /etc/group "$ROOT/etc/group"
mount -t tmpfs -o size=2g,nosuid,nodev tmpfs "$ROOT/tmp"
mount -t tmpfs -o size=512m,nosuid,nodev tmpfs "$ROOT/out"
mount -t tmpfs -o size=512m,nosuid,nodev tmpfs "$ROOT/work"
mount --bind "$PWD/../yolo1" "$ROOT/yolo1"
mknod -m 666 "$ROOT/dev/null" c 1 3 2>/dev/null || true
mknod -m 666 "$ROOT/dev/urandom" c 1 9 2>/dev/null || true
chroot "$ROOT" /yolo1/bin/python -I -B -c 'import sys; print("prefix", sys.prefix); import torch; print("torch", torch.__version__); import numpy; print("numpy", numpy.__version__)'
