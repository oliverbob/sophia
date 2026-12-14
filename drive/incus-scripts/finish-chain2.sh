#!/bin/bash
# Second-attempt chain: clean locks -> DNS fix -> install -> bake (--force) -> verify -> clone.
set -x
[ -f /tmp/opencode/05-static.network ] || printf '[Match]\nName=eth0\n\n[Network]\nAddress=10.88.0.200/24\nGateway=10.88.0.1\nDNS=1.1.1.1\n' > /tmp/opencode/05-static.network
incus file push /tmp/opencode/05-static.network ubuntu-base/etc/systemd/network/05-static.network
incus exec ubuntu-base -- systemctl restart systemd-networkd 2>/dev/null || true
sleep 3
incus exec ubuntu-base -- sh -c 'pkill -9 -f apt-get 2>/dev/null; rm -f /var/lib/dpkg/lock-frontend /var/cache/apt/archives/lock /var/lib/apt/lists/lock 2>/dev/null; systemctl disable --now systemd-resolved 2>/dev/null; rm -f /etc/resolv.conf; printf "nameserver 1.1.1.1\nnameserver 10.88.0.1\n" > /etc/resolv.conf; sleep 2; getent hosts archive.ubuntu.com | head -1'
incus exec ubuntu-base -- sh -c 'set -e; export DEBIAN_FRONTEND=noninteractive; apt-get clean; rm -rf /var/lib/apt/lists/*; apt-get update -qq; apt-get install -y -qq git curl gnupg ca-certificates; mkdir -p /etc/apt/keyrings; curl -fsSL https://dl.cloudsmith.io/public/caddy/stable/gpg.key | gpg --dearmor --yes -o /etc/apt/keyrings/caddy.gpg; echo "deb [signed-by=/etc/apt/keyrings/caddy.gpg] https://dl.cloudsmith.io/public/caddy/stable/deb/debian any-version/main" > /etc/apt/sources.list.d/caddy.list; apt-get update -qq; apt-get install -y -qq caddy php mysql-server php-fpm; systemctl enable --now caddy mysql php-fpm 2>/dev/null || systemctl enable --now caddy mysql php-fpm8.4 2>/dev/null || true; echo INSTALLS-DONE; php -v | head -1; mysql --version; caddy version | head -1; git --version; curl --version | head -1; ls /usr/sbin/php-fpm* 2>/dev/null | head -1'
incus publish ubuntu-base --alias ubuntu-server-base --force
incus launch ubuntu-server-base bakecheck
sleep 8
incus exec bakecheck -- sh -c 'php -v | head -1; git --version; caddy version | head -1; mysql --version; ls /usr/sbin/php-fpm* 2>/dev/null | head -1'
incus delete --force bakecheck
incus delete --force ubuntu-base
incus launch ubuntu-server-base ubuntu-base
sleep 10
incus exec ubuntu-base -- sh -c 'ip -4 -br a show eth0 | head -1; php -v | head -1; git --version; caddy version | head -1; mysql --version; systemctl is-active mysql caddy php-fpm 2>/dev/null | tr "\n" " "; echo; echo CLONE-DONE'
