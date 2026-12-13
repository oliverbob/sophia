#!/bin/sh
# Incus container entrypoint: start daemon, then init if needed.
# State lives on the host at drive/incus/state via bind mount.

# Start the daemon in the background
incusd --group incus --debug &
DAEMON_PID=$!

# Wait for the unix socket to appear
for i in $(seq 1 30); do
    [ -S /var/lib/incus/unix.socket ] && break
    sleep 1
done

# If not initialized, run init (this requires the daemon to be running)
if [ ! -d /var/lib/incus/server ]; then
    echo "Initializing Incus..."
    incus admin init --auto --network-port=8443 --storage-backend=dir
fi

# Keep the daemon running in the foreground
wait $DAEMON_PID
