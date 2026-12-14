#!/usr/bin/env bash
# Qwen3.5-0.8B on the D-Robotics RDK X5: text on the CPU, pictures on the BPU, fully offline.
#
#   curl -fsSL https://raw.githubusercontent.com/shockley6668/qwen3.5-rdk-x5/main/install.sh | bash
#
# Installs into ~/qwen35 (about 1.2 GB) and changes nothing else without asking.
#   bash -s -- --yes        answer yes to the BPU memory question (the board still has to be rebooted by you)
#   bash -s -- --text-only  no vision models (about 0.5 GB)
#   QWEN_DIR=/some/dir      install somewhere else
set -euo pipefail

main() { # a function, so that a half-downloaded script does nothing
  local dir=${QWEN_DIR:-$HOME/qwen35} yes=0 text=0 a
  for a in "$@"; do case $a in --yes) yes=1 ;; --text-only) text=1 ;; *) die "unknown option $a" ;; esac; done

  say "Checking the board"
  [ "$(uname -m)" = aarch64 ] || die "this is for the RDK X5 (aarch64), not $(uname -m)"
  for a in curl tar sha256sum python3; do command -v $a >/dev/null || die "please install $a first"; done
  grep -qw asimddp /proc/cpuinfo || [ -n "${QWEN_FORCE:-}" ] || die "this CPU lacks the dot product instructions the programs were built for"
  local soc; soc=$(cat /sys/class/socinfo/soc_name 2>/dev/null || true)
  case $soc in X5*) echo "found $soc" ;; *) echo "warning: this does not look like an RDK X5 (${soc:-unknown chip}); pictures will run on the CPU" ;; esac
  mkdir -p "$dir/models"; local free need=1400000; [ $text = 1 ] && need=600000
  free=$(df -Pk "$dir" | awk 'NR==2{print $4}'); [ "$free" -gt $need ] || die "not enough disk space in $dir"

  say "Downloading to $dir (resumes if interrupted)"
  get qwen35-x5-runtime.tar.gz "$dir" cce068bec271234d6f73a5ac1900cc2d2afcacc360afbeed62260492a09738b2
  tar -xzf "$dir/qwen35-x5-runtime.tar.gz" -C "$dir"
  for a in run.sh ask_image.py ollama_api.py no_think.jinja; do # the newest scripts, whole or not at all
    curl -fsSL --retry 5 -o "$dir/.$a.new" "$RAW/scripts/$a" || die "could not download $a"; mv "$dir/.$a.new" "$dir/$a"; done
  chmod +x "$dir"/*.sh "$dir"/*.py
  get qwen3.5-0.8b-x5-s8.gguf "$dir/models" 3fbfbeeffccd616be9038d2eb4a66817246caecf45536977537b8b17b6d2f1bd
  if [ $text = 0 ]; then
    get mmproj-F16.gguf "$dir/models" 56e4c6cfe73b0c82e3e82bc518d7591997e61d81f723fc41a586f4fa69ea2453
    get qwen35_vit_x5_448x448.bin "$dir/models" c345535cc71e8bb93caca0a3177a726e51407cb8a7ad112daa59bece6ccbe850
    get qwen35_vit_x5_576x352.bin "$dir/models" 7a9decb68deb37d0220b8046b542e017694c47030a4b06b52f534721a6ae6fc6
    get qwen35_vit_x5_352x576.bin "$dir/models" c9e72dc756c3ebc9f380209444074e4b53cf0e4621273642de206c28f8a3aa68
    bpu_memory $yes
  fi

  say "Done"
  cat <<TXT
Chat window:          HOST=0.0.0.0 $dir/run.sh web     then open the address it prints in any browser on your network
Chat in the terminal: $dir/run.sh chat
Ask about a picture:  $dir/run.sh see $dir/eagle.jpg "What is in this picture?"
Remove everything:    rm -r $dir
TXT
}

REPO=ShockleyWong/Qwen3.5-0.8B-RDK-X5-GGUF
RAW=https://raw.githubusercontent.com/shockley6668/qwen3.5-rdk-x5/${QWEN_REF:-main}
get() { # file dir sha256
  local out=$2/$1 base
  if [ -f "$out" ] && echo "$3  $out" | sha256sum -c --status; then echo "have $1"; return; fi
  for base in ${HF_ENDPOINT:-https://huggingface.co} https://hf-mirror.com; do
    if [ -f "$out.part" ] && echo "$3  $out.part" | sha256sum -c --status; then mv "$out.part" "$out"; return; fi # finished, then interrupted
    echo "$1"
    curl -fL --retry 5 --retry-delay 3 -C - --progress-bar -o "$out.part" "$base/$REPO/resolve/main/$1" || continue
    if echo "$3  $out.part" | sha256sum -c --status; then mv "$out.part" "$out"; return; fi
    echo "checksum mismatch, trying again from another server"; rm -f "$out.part"
  done
  die "could not download $1"
}

bpu_memory() { # the vision model needs one 450 MB block; the default pools are 320 MB
  local su="" mb=0 h v ans=n
  [ "$(id -u)" = 0 ] || su=sudo
  for h in cma_reserved carveout; do v=$($su awk '/total size/{print int($5/1048576)}' /sys/kernel/debug/ion/heaps/$h 2>/dev/null || true); [ "${v:-0}" -gt $mb ] && mb=$v; done
  if [ $mb -ge 600 ]; then echo "BPU memory is large enough ($mb MB pools)"; return; fi
  say "BPU memory"
  if ! grep -q do_config_ion_memory_x5 "$(command -v srpi-config 2>/dev/null || echo /dev/null)"; then
    echo "Please set ION memory to 1.6 GB in srpi-config (Performance Options) and reboot. Until then pictures run on the CPU, about 17 s each."; return; fi
  echo "The vision model needs a bigger block of BPU memory than the default."
  echo "This reserves 1.6 GB of RAM for the BPU (srpi-config, 320+640+640 MB), keeps a backup of /boot/config.txt, and needs a reboot."
  if [ "$1" = 1 ]; then ans=y; elif { : < /dev/tty; } 2>/dev/null; then printf 'Change it? [y/N] ' > /dev/tty; read -r ans < /dev/tty || ans=n; fi
  case $ans in y|Y|yes) [ -e /boot/config.txt.bak-qwen35 ] || $su cp -a /boot/config.txt /boot/config.txt.bak-qwen35 2>/dev/null || true
      $su srpi-config nonint do_config_ion_memory_x5 "320MB+640MB+640MB" && sync
      echo "Changed. Reboot before using pictures:  sudo reboot"; echo "Undo:  sudo cp /boot/config.txt.bak-qwen35 /boot/config.txt && sudo reboot" ;;
    *) echo "Left as it is. Pictures will run on the CPU, about 17 s each. Run the installer again to change it." ;; esac
}
say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
die() { echo "error: $*" >&2; exit 1; }
main "$@"
