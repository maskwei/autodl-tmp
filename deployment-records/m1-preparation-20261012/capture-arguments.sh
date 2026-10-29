#!/bin/bash
set -eu
printf '%s\n' "$@" > "${SFC_ARGUMENT_CAPTURE:?}"
