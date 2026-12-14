#!/bin/bash
# Chain 4: recreate instance, install with corrected caddy line, free alias, publish with --force, verify.
set -x
incus launch ubuntu-server-base ubuntu-base
sleep 5
incus exec ubuntu-base -- sh -c 'systemctl disable --now systemd-resolved 2>/dev/null; rm -f /etc/resolv.conf; printf "nameserver 10.88.0.1\nnameserver 1.1.1.1\n" > /etc/resolv.conf; sleep 2; getent hosts archive.ubuntu.com | head -1'
incus exec ubuntu-base -- sh -c 'set -e; export DEBIAN_FRONTEND=noninteractive PATH=/usr/sbin:/usr/local/sbin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin; apt-get clean; rm -rf /var/lib/apt/lists/*; apt-get update -qq; apt-get install -y -qq git curl gnupg ca-certificates; mkdir -p /etc/apt/keyrings; curl -fsSL https://dl.cloudsmith.io/public/caddy/stable/gpg.key | gpg --dearmor --yes -o /etc/apt/keyrings/caddy.gpg; echo "deb [signed-by=/etc/apt/keyrings/caddy.gpg] https://dl.cloudsmith.io/public/caddy/stable/deb/debian any-version main" > /etc/apt/sources.list.d/caddy.list; apt-get update -qq; apt-get install -y -qq caddy php mysql-server php-fpm; systemctl enable --now caddy mysql php-fpm 2>/dev/null || systemctl enable --now caddy mysql php-fpm8.4 2>/dev/null || true; echo INSTALLS-DONE; php -v | head -1; mysql --version; caddy version | head -1; git --version; curl --version | head -1; ls /usr/sbin/php-fpm* 2>/dev/null | head -1'
OLD=$(incus image list --format json | python3 -c 'import json,sys
for i in json.load(sys.stdin):
    als = i.get("aliases") or i.get("alias") or []
    if isinstance(als, str): als = [als]
    if "ubuntu-server-base" in als:
        print(i["fingerprint"]); break')
echo "OLD=$OLD"
[ -n "$OLD" ] && incus image delete "$OLD"
incus publish ubuntu-base --alias ubuntu-server-base --force
incus list | tail -2
incus exec ubuntu-base -- sh -c 'ip -4 -br a | head -2; php -v | head -1; git --version; caddy version | head -1; mysql --version; systemctl is-active mysql caddy php-fpm 2>/dev/null | tr "\n" " "; echo; echo CHAIN4-DONE'
