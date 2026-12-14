#!/usr/bin/env bash
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_run_one.sh" proposed_swin_cgan "$@"
