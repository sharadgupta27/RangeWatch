#!/bin/sh
# Behind another reverse proxy (TLS terminator, Kubernetes Ingress), $remote_addr is that proxy
# and all users would share one sign-in rate limit. SDM_TRUSTED_PROXIES (space-separated
# addresses / CIDRs) lists the proxies whose X-Forwarded-For header is believed.
set -eu
mkdir -p /etc/nginx/sdm
: > /etc/nginx/sdm/realip.conf
[ -n "${SDM_TRUSTED_PROXIES:-}" ] || exit 0
for net in $SDM_TRUSTED_PROXIES; do
  printf 'set_real_ip_from %s;\n' "$net" >> /etc/nginx/sdm/realip.conf
done
printf 'real_ip_header X-Forwarded-For;\nreal_ip_recursive on;\n' >> /etc/nginx/sdm/realip.conf
echo "sdm-realip: trusting X-Forwarded-For from ${SDM_TRUSTED_PROXIES}"
