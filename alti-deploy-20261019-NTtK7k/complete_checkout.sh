#!/bin/bash
set -u
cd /root/autodl-tmp/transformer-contributions || exit 1
timeout 300 git -c http.version=HTTP/1.1 -c http.lowSpeedLimit=1024 -c http.lowSpeedTime=45 sparse-checkout disable
checkout_rc=$?
printf '%s\n' "$checkout_rc" > /root/autodl-tmp/alti-deploy-20261019-NTtK7k/checkout.exit
exit "$checkout_rc"
