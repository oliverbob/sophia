#!/bin/sh
set -eu
export DEBIAN_FRONTEND=noninteractive
export PATH=/usr/sbin:/usr/local/sbin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
getent hosts archive.ubuntu.com >/dev/null 2>&1 || { rm -f /etc/resolv.conf; printf "nameserver 1.1.1.1\nnameserver 10.88.0.1\n" > /etc/resolv.conf; }
mkdir -p /etc/apt/keyrings
apt-get update -qq
apt-get install -y -qq git curl gnupg ca-certificates
curl -fsSL https://dl.cloudsmith.io/public/caddy/stable/gpg.key | gpg --dearmor --yes -o /etc/apt/keyrings/caddy.gpg
echo "deb [signed-by=/etc/apt/keyrings/caddy.gpg] https://dl.cloudsmith.io/public/caddy/stable/deb/debian any-version/main" > /etc/apt/sources.list.d/caddy.list
apt-get update -qq
apt-get install -y -qq caddy php mysql-server
systemctl enable --now caddy mysql 2>/dev/null || true
echo "--- versions ---"
php -v | head -1
mysql --version
caddy version | head -1
git --version
curl --version | head -1
echo INSTALL-INCUS-COMPLETE
