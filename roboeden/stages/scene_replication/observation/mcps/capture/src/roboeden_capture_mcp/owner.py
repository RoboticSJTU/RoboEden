"""Run-scoped capture owner. A disconnected caller never cancels or repeats a request."""
import argparse
import base64
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import socketserver


SOCKET = '.capture-owner.sock'


def run_directory():
    return Path(os.environ['ROBOEDEN_CAPTURE_OUTPUT']).parent


@contextmanager
def socket_path(directory):
    # Use a short socket address even when the checkout path is long.
    fd = os.open(directory, os.O_DIRECTORY | os.O_RDONLY)
    try:
        yield f'/proc/self/fd/{fd}/{SOCKET}'
    finally:
        os.close(fd)


def request(name, arguments):
    with socket_path(run_directory()) as address, socket.socket(socket.AF_UNIX) as client:
        try:
            client.connect(address)
        except (FileNotFoundError, ConnectionRefusedError) as exc:
            raise RuntimeError('No capture owner. Start the run-scoped capture_session.py service first.') from exc
        with client.makefile('rwb') as stream:
            stream.write(json.dumps({'tool': name, 'arguments': arguments}).encode() + b'\n')
            stream.flush()
            reply = stream.readline()
    if not reply:
        raise RuntimeError('Owner connection lost; query status. Do not repeat a motion request.')
    result = json.loads(reply)
    if 'error' in result:
        raise RuntimeError(result['error'])
    return result['value']


def pin_host_instance(endpoint):
    from roboeden_runtime.capture_transport import probe_capture_endpoint
    try:
        ready = json.loads((endpoint / 'bridge_ready.json').read_text())
    except FileNotFoundError:
        return  # Legacy deployment without managed generations.
    if 'host_instance' not in ready:
        return
    instance = ready['host_instance']
    if ready.get('state') != 'ready' or not instance or probe_capture_endpoint(endpoint / 'bridge.sock') != instance:
        raise RuntimeError('The supervised host is not ready or changed during owner startup')
    os.environ['ROBOEDEN_CAPTURE_HOST_INSTANCE'] = instance


def serve():
    from . import server
    run = run_directory()
    endpoint = Path(os.environ['ROBOEDEN_CAPTURE_SOCKET']).parent
    os.umask(0o077)
    # Different chats or run names cannot own the same public controller.
    with (endpoint/'.capture-owner.lock').open('a') as lock, socket_path(run) as address:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pin_host_instance(endpoint)
        marker = run/'.capture-owner-used'
        # Never adopt an old run after owner loss. Its last command may have executed.
        with marker.open('x') as f:
            print('Single-use session. Inspect the ledger before offline recovery.', file=f)
        class Handler(socketserver.StreamRequestHandler):
            timeout = 15  # An abandoned partial request must not block other clients.

            def handle(self):
                try:
                    msg = json.loads(self.rfile.readline(1 << 20))
                    name, args = msg['tool'], msg['arguments']
                    if name == 'release':
                        if server._process is not None and server._process.poll() is None:
                            raise RuntimeError('Recorder still running; release refused')
                        if server._process is not None:
                            server.capture_status()  # Finalize interrupted evidence if necessary.
                        from roboeden_runtime.capture_release import announce_end
                        announce_end(endpoint, os.environ.get('ROBOEDEN_CAPTURE_HOST_INSTANCE'), 'capture_released')
                        self.server.released = True
                        value = {'status': 'released'}
                    else:
                        fn, adapter = server.OWNER_TOOLS[name]
                        value = adapter.dump_python(fn(**args), mode='json')
                    result = {'value': value}
                except Exception as exc:
                    result = {'error': f'{type(exc).__name__}: {exc}'}
                try:
                    self.wfile.write(json.dumps(result).encode() + b'\n')
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    pass  # The request was already handled; never replay it.
        with socketserver.UnixStreamServer(address, Handler) as listener:
            try:
                listener.released = False
                while not listener.released:
                    listener.handle_request()
            finally:
                (run/SOCKET).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('serve','call'))
    parser.add_argument('tool', nargs='?')
    parser.add_argument('arguments', nargs='?', default='{}')
    args = parser.parse_args()
    if args.action == 'serve':
        if os.environ.get('ROBOEDEN_STAGE') != 'capture':
            parser.error('Launch the owner through the capture stage sandbox')
        serve()
        return
    result = request(args.tool, json.loads(args.arguments))
    if isinstance(result, list):
        # Shell clients get inspectable native images, not base64 on stdout.
        for block in result:
            if block.get('type') == 'image':
                data = base64.b64decode(block.pop('data'), validate=True)
                suffix = '.png' if block['mimeType'] == 'image/png' else '.jpg'
                path = run_directory()/'client_previews'/(hashlib.sha256(data).hexdigest()+suffix)
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(data)
                block['path'] = str(path)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
