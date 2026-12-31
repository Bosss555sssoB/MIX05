#!/bin/sh
# Finder launcher for the public package. No weights are bundled.
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ] || [ ! -f engine/whole.dylib ] || [ ! -f engine/control/whole.dylib ]; then
    echo "Setting up Python dependencies and Metal for MIX05."
    ./setup.sh
fi
if [ ! -f models/mix05.bfl ] || [ ! -f models/config.json ] || [ ! -f models/tokenizer.json ]; then
    printf '%s\n' 'The first run downloads up to 6.18 GB and verifies a compressed copy.' \
      'Allow 16 GB of free storage. Please review the Qwen Research License at' \
      'https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE'
    printf 'Continue with setup and chat? [y/N] '
    read -r reply
    case "$reply" in
      [Yy]|[Yy][Ee][Ss])
          ./mix05 fetch
          ./mix05 pack
          ./mix05 verify
          ;;
      *) exit 0 ;;
    esac
fi
printf '%s\n' 'Type one question for lower memory use, or press Enter for interactive chat.'
printf 'Question > '
IFS= read -r question
if [ -n "$question" ]; then
    ./mix05 chat -- "$question"
    printf 'Press Enter to close. '
    IFS= read -r reply || true
else
    exec ./mix05 chat
fi
