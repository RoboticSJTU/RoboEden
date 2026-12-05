"""Prepare a networked stage Codex login without persisting host credentials in a run."""
import asyncio
import base64
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit


def access_remaining(tokens):
    try:
        claims = tokens['access_token'].split('.')[1]
        return float(json.loads(base64.urlsafe_b64decode(claims + '==='))['exp']) - time.time()
    except (IndexError, KeyError, ValueError, TypeError):
        raise ValueError('The host Codex access token has no usable expiration') from None


async def host_rpc(codex, method, params):
    """Ask the trusted host CLI to refresh its own login or model cache."""
    p = await asyncio.create_subprocess_exec(
        codex, 'app-server', '--stdio', stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    async def rpc(idx, method, params):
        p.stdin.write(json.dumps(dict(id=idx, method=method, params=params)).encode()+b'\n')
        await p.stdin.drain()
        while line := await p.stdout.readline():
            row = json.loads(line)
            if row.get('id') == idx:
                if 'error' in row: break
                return
        raise ValueError(f'Host Codex request {method} failed; check host login and connectivity')
    try:
        async with asyncio.timeout(40):
            await rpc(1, 'initialize', {'clientInfo': {'name':'roboeden_launcher','version':'1'}})
            p.stdin.write(b'{"method":"initialized"}\n')
            await rpc(2, method, params)
    except TimeoutError:
        raise ValueError(f'Host Codex request {method} timed out; check host connectivity') from None
    finally:
        if p.returncode is None:
            try:
                p.terminate()
            except ProcessLookupError:
                pass
        try:
            await asyncio.wait_for(p.wait(), timeout=3)
        except TimeoutError:
            if p.returncode is None:
                try:
                    p.kill()
                except ProcessLookupError:
                    pass
            await p.wait()


def delegated_auth(profile, codex):
    def load():
        try:
            data = json.loads((profile/'auth.json').read_bytes())
            if data.get('auth_mode') not in (None,'chatgpt') or not data['tokens']['account_id']:
                raise ValueError
            return data
        except (OSError, KeyError, ValueError, TypeError):
            raise ValueError('Networked Codex needs a host ChatGPT login. Run codex login on the host once, or use --no-codex-bootstrap for separate authentication.') from None
    auth = load()
    if access_remaining(auth['tokens']) < 3600:
        asyncio.run(host_rpc(codex, 'account/read', {'refreshToken':True}))
        auth = load()
    if access_remaining(auth['tokens']) < 3600:
        raise ValueError('Host Codex login is expired or near expiry; renew it on the host')
    # Explicit allowlist: no host refresh token, API key or additional credential fields.
    tokens = {k:auth['tokens'][k] for k in ('access_token','id_token','account_id')}
    tokens['refresh_token'] = ''
    return dict(auth_mode='chatgpt', tokens=tokens, last_refresh=auth.get('last_refresh'))


def proxy_args(env):
    args = []
    for name in ('https_proxy','HTTPS_PROXY','http_proxy','HTTP_PROXY','all_proxy','ALL_PROXY','no_proxy','NO_PROXY'):
        value = env.get(name)
        if not value: continue
        if name.lower() != 'no_proxy':
            parsed = urlsplit(value)
            if (parsed.scheme not in ('http','https','socks5','socks5h') or not parsed.hostname
                    or parsed.username is not None or parsed.password is not None
                    or parsed.query or parsed.fragment or parsed.path not in ('','/')):
                raise ValueError('The stage launcher supports credential-free network proxy URLs only')
        args += ['--setenv',name,value]
    return args


@contextmanager
def codex_bootstrap(command, run, profile, codex):
    """Use anonymous read-only mounts; the task planner links to this run's login."""
    home = run/'.codex'
    if home.resolve()!=home or not home.is_dir():
        raise ValueError('Unsafe run-local Codex home')
    extras=proxy_args(os.environ)
    fds=[]
    with ExitStack() as cleanup:
        def mount(name, data):
            fd=os.memfd_create('roboeden-codex',os.MFD_CLOEXEC)
            stream=cleanup.enter_context(os.fdopen(fd,'wb'))
            stream.write(json.dumps(data).encode());stream.flush();stream.seek(0)
            extras.extend(['--perms','0400','--ro-bind-data',str(fd),str(home/name)])
            fds.append(fd)
        for name in ('auth.json','models_cache.json'):
            path=home/name
            if path.is_symlink() or (path.exists() and not path.is_file()):
                raise ValueError(f'Unsafe run-local {name}')
            # Bubblewrap may leave an empty mountpoint; it is not a saved login.
            if path.exists() and path.stat().st_size: continue
            if name=='auth.json':
                mount(name, delegated_auth(profile,codex))
            else:
                for attempt in range(2):
                    try:
                        catalog=json.loads((profile/name).read_bytes())
                        models=catalog['models']
                        if not isinstance(models,list) or not models:raise ValueError
                        break
                    except (OSError,KeyError,ValueError,TypeError):
                        if attempt:
                            raise ValueError('Host Codex could not populate its model catalog; check connectivity') from None
                        asyncio.run(host_rpc(codex,'model/list',{'limit':1}))
                # Retain freshness/version metadata for the CLI parser, never host identity.
                mount(name, {key:catalog[key] for key in ('models','fetched_at','client_version','etag') if key in catalog})
        idx=command.index('--chdir')
        yield command[:idx]+extras+command[idx:],tuple(fds)
