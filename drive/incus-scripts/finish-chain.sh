#!/bin/bash
# Unified finish chain: guest DNS fix -> clean package install -> bake image -> clone instance.
set -x
# 1. fix guest DNS: drop resolved-without-upstream, static resolv.conf
incus exec ubuntu-base -- sh -c 'systemctl disable --now systemd-resolved 2>/dev/null; rm -f /etc/resolv.conf; printf "nameserver 1.1.1.1\nnameserver 10.88.0.1\n" > /etc/resolv.conf; sleep 2; getent hosts archive.ubuntu.com | head -1'
# 2. clean install everything
incus exec ubuntu-base -- sh -c 'set -e; export DEBIAN_FRONTEND=noninteractive; apt-get clean; rm -rf /var/lib/apt/lists/*; apt-get update -qq; apt-get install -y -qq git curl gnupg ca-certificates; mkdir -p /etc/apt/keyrings; curl -fsSL https://dl.cloudsmith.io/public/caddy/stable/gpg.key | gpg --dearmor --yes -o /etc/apt/keyrings/caddy.gpg; echo "deb [signed-by=/etc/apt/keyrings/caddy.gpg] https://dl.cloudsmith.io/public/caddy/stable/deb/debian any-version/main" > /etc/apt/sources.list.d/caddy.list; apt-get update -qq; apt-get install -y -qq caddy php mysql-server php-fpm; systemctl enable --now caddy mysql php-fpm 2>/dev/null || true; echo INSTALLS-DONE; php -v | head -1; mysql --version; caddy version | head -1; git --version; curl --version | head -1; ls /usr/sbin/php-fpm* 2>/dev/null | head -1'
# 3. bake into the image alias
incus exec ubuntu-base -- sh -c 'systemctl stop mysql php-fpm caddy 2>/dev/null; apt-get clean; rm -rf /var/lib/mysql/* /var/cache/apt/* /var/log/journal/* 2>/dev/null; rm -f /install.sh; echo CLEANED'
incus publish ubuntu-base --alias ubuntu-server-base
# 4. verify via throwaway, then replace ubuntu-base with a clone of the baked image
incus launch ubuntu-server-base bakecheck
sleep 8
incus exec bakecheck -- sh -c 'php -v | head -1; git --version; caddy version | head -1; mysql --version; ls /usr/sbin/php-fpm* 2>/dev/null | head -1'
incus delete --force bakecheck
incus delete --force ubuntu-base
incus launch ubuntu-server-base ubuntu-base
sleep 10
incus exec ubuntu-base -- sh -c 'ip -4 -br a show eth0 | head -1; php -v | head -1; caddy version | head -1; mysql --version; systemctl is-active mysql caddy php-fpm 2>/dev/null | tr "\n" " "; echo; echo CLONE-DONE'
