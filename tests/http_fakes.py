"""Exercise the HTTP handler with in-memory request and response bytes."""

from io import BytesIO
import json
import socket

from tensorfold.server.http import make_handler


def json_post_request(path, body):
    payload = json.dumps(body).encode()
    return (f"POST {path} HTTP/1.0\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(payload)}\r\n\r\n").encode() + payload


class MemoryConnection:
    def __init__(self, incoming):
        self._incoming = incoming
        self.output = bytearray()

    def makefile(self, *args):
        return BytesIO(self._incoming)

    def sendall(self, data):
        self.output.extend(data)


class SocketConnection(MemoryConnection):
    def __init__(self, incoming, connected):
        super().__init__(incoming)
        self._connected = connected

    def fileno(self):
        return self._connected.fileno()

    def recv(self, *args):
        return self._connected.recv(*args)


def post(app, body, path="/v1/chat/completions"):
    incoming = json_post_request(path, body)
    connected, peer = socket.socketpair()
    try:
        connection = SocketConnection(incoming, connected)
        make_handler(app)(connection, ("127.0.0.1", 0), None)
    finally:
        connected.close()
        peer.close()
    headers, response = bytes(connection.output).split(b"\r\n\r\n", 1)
    return int(headers.split()[1]), response.decode()
