import socket, sys
lan = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
tests = [("10.99.0.1", 22), ("10.99.0.1", 53), ("10.99.0.1", 80), (lan, 22), ("1.1.1.1", 53)]
for host, port in tests:
    try:
        s = socket.create_connection((host, port), timeout=3)
        print("%s:%s OPEN" % (host, port))
        s.close()
    except Exception as e:
        print("%s:%s FAIL %s" % (host, port, type(e).__name__))
