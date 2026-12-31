import select
import socket
import threading
from typing import Callable


class RequestCancelled(Exception):
    pass


class Cancellation:
    def __init__(self, disconnected: Callable[[], bool] | None = None):
        self._event = threading.Event()
        self._disconnected = disconnected

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        if not self._event.is_set() and self._disconnected is not None and self._disconnected():
            self.cancel()
        return self._event.is_set()

    def check(self) -> None:
        if self.cancelled:
            raise RequestCancelled("request cancelled")


def _readable(connection: socket.socket) -> bool:
    """Use poll where supported so cancellation also works above descriptor 1023."""
    if hasattr(select, "poll"):
        poll = select.poll()
        poll.register(connection, select.POLLIN | select.POLLPRI)
        return bool(poll.poll(0))
    ready, _, _ = select.select([connection], [], [], 0)
    return bool(ready)


def socket_cancellation(connection: socket.socket, *, stopping: threading.Event | None = None) -> Cancellation:
    """Cancel on peer disconnect or the owning server's explicit shutdown."""
    def disconnected() -> bool:
        if stopping is not None and stopping.is_set():
            return True
        try:
            if connection.fileno() < 0:
                return True
            if not _readable(connection):
                return False
            return connection.recv(1, socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0)) == b""
        except BlockingIOError:
            return False
        except OSError:
            return True
        except ValueError:
            return False

    return Cancellation(disconnected)
