set -euo pipefail
ROOT="$PWD/.runtime/lab-root"
rm -rf "$ROOT"
mkdir -p "$ROOT"/{usr,lib,lib64,etc,dev,tmp,work,out,yolo1,research}
mkdir -p "$ROOT/etc/ld.so.conf.d"
touch "$ROOT/etc/ld.so.cache" "$ROOT/etc/ld.so.conf"
chmod 755 "$ROOT" "$ROOT"/{usr,lib,lib64,etc,dev,tmp,work,out,yolo1,research}
mount --make-rprivate /
mount --bind /usr "$ROOT/usr"; mount -o remount,bind,ro "$ROOT/usr"
mount --bind /lib "$ROOT/lib"; mount -o remount,bind,ro "$ROOT/lib"
mount --bind /lib64 "$ROOT/lib64"; mount -o remount,bind,ro "$ROOT/lib64"
mount --bind /etc/ld.so.cache "$ROOT/etc/ld.so.cache"
mount --bind /etc/ld.so.conf "$ROOT/etc/ld.so.conf"
mount --bind /etc/ld.so.conf.d "$ROOT/etc/ld.so.conf.d"
mount -t tmpfs -o size=512m,nosuid,nodev,mode=1777 tmpfs "$ROOT/tmp"
mount --bind "$PWD/../yolo1" "$ROOT/yolo1"; mount -o remount,bind,ro "$ROOT/yolo1"
mount --bind "$PWD/kernel" "$ROOT/research"; mount -o remount,bind,ro "$ROOT/research"
chown 61001:61001 "$ROOT/work" "$ROOT/out"
mknod -m 666 "$ROOT/dev/null" c 1 3 2>/dev/null || true
mknod -m 666 "$ROOT/dev/urandom" c 1 9 2>/dev/null || true
mknod -m 666 "$ROOT/dev/zero" c 1 5 2>/dev/null || true
cat > "$ROOT/work/probe.py" <<'PY'
import os, socket, sys, torch
print("uid", os.getuid(), "euid", os.geteuid())
print("torch", torch.__version__)
try:
    socket.create_connection(("1.1.1.1", 80), timeout=1)
    print("NETWORK_OPEN")
except Exception as exc:
    print("NETWORK_BLOCKED", type(exc).__name__)
for path in ("/root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/stage-1/run_baseline.py",
             "/etc/shadow", "/research/common.py"):
    print(path, os.path.exists(path))
try:
    open("/usr/probe-write", "w").write("x")
    print("USR_WRITABLE")
except Exception as exc:
    print("USR_READONLY", type(exc).__name__)
PY
chown 61001:61001 "$ROOT/work/probe.py"
chroot --userspec=61001:61001 "$ROOT" /yolo1/bin/python -I -B /work/probe.py
