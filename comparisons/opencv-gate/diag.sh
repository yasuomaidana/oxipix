#!/usr/bin/env bash
# Diagnostics (bench branch, never merged): page faults of a call of warp + blur by the thread that calls it.
set -u
cd "$(dirname "$0")"
mkdir -p bin
lscpu | grep -E 'Model name' || true
echo "glibc: $(ldd --version | head -1)"
echo "THP: $(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null)"
echo "page size: $(getconf PAGESIZE); threads: $(nproc)"
sudo apt-get install -y -q strace >/dev/null 2>&1 || true
set -e
c++ -O3 -std=c++17 cpp/*.cpp $(pkg-config --cflags --libs opencv5) -o bin/gate_cpp
cargo build -q --release --no-default-features --features warp,blur,blurinto,canny,sharpen,median,filter2d
cp target/release/cvg-bench bin/ox
bin/ox prep data assets 451x300 1920x1080 3840x2160
set +e
export CVG_DIAG=1

# one <command...>: "ms faults_per_call" of the fastest of 3 runs.
one() {
  for _ in 1 2 3; do
    "$@" 2>err.txt | grep -o '"ms": *[0-9.e-]*' | sed 's/.*: *//' | tr '\n' ' '
    grep -o 'faults_per_call [0-9.e+-]*' err.txt | sed 's/.* //'
  done | sort -g | head -1
}

echo "===== ms and minor page faults per call (fastest of 3)"
for k in warp_blur warp_blur_into warp_affine; do
  for s in 451x300 1920x1080 3840x2160; do
    echo "$k $s opencv-all: $(one bin/gate_cpp data $k $s all) | opencv-one: $(one bin/gate_cpp data $k $s one)"
    for m in all one direct thread; do
      echo "$k $s oxipix-$m: $(one bin/ox cell data $k $s $m)" \
        "| arena1: $(MALLOC_ARENA_MAX=1 one bin/ox cell data $k $s $m)" \
        "| notrim: $(MALLOC_TRIM_THRESHOLD_=1073741824 MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TOP_PAD_=268435456 one bin/ox cell data $k $s $m)"
    done
  done
done

echo "===== other kernels at 1920x1080: ms and minor page faults per call (fastest of 3)"
for k in gaussian10_rgb gaussian14_gray unsharp canny median5_rgb filter2d_box_rgb; do
  echo "$k opencv-all: $(one bin/gate_cpp data $k 1920x1080 all)" \
    "| oxipix-all: $(one bin/ox cell data $k 1920x1080 all)" \
    "| oxipix-direct: $(one bin/ox cell data $k 1920x1080 direct)" \
    "| oxipix-one: $(one bin/ox cell data $k 1920x1080 one)"
done

echo "===== glibc arenas after the cell (malloc_stats), warp_blur 1920x1080"
for m in direct all one thread; do
  echo "--- oxipix $m"
  bin/ox cell data warp_blur 1920x1080 $m 2>&1 >/dev/null | grep -E 'Arena|system bytes|in use bytes|faults|mmap' | tr '\n' ' '
  echo
done

echo "===== memory system calls of the whole cell (strace -f -c), warp_blur"
for s in 1920x1080 3840x2160; do
  for m in direct all one thread; do
    echo "--- oxipix $s $m"
    strace -f -c -e trace=madvise,munmap,mmap,brk,mprotect -o strace.txt bin/ox cell data warp_blur $s $m 2>err.txt >/dev/null
    grep -o 'faults_per_call.*' err.txt
    grep -E 'madvise|munmap|mmap|brk|mprotect' strace.txt | awk '{print $NF": "$4" calls"}' | tr '\n' ' '
    echo
  done
  echo "--- opencv $s all"
  strace -f -c -e trace=madvise,munmap,mmap,brk,mprotect -o strace.txt bin/gate_cpp data warp_blur $s all 2>err.txt >/dev/null
  grep -o 'faults_per_call.*' err.txt
  grep -E 'madvise|munmap|mmap|brk|mprotect' strace.txt | awk '{print $NF": "$4" calls"}' | tr '\n' ' '
  echo
done
