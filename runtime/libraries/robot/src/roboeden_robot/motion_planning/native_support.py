"""Versioned VAMP patch verification and strict Cricket mask-kernel generation."""
from pathlib import Path
import hashlib
import json
import re
import subprocess


def ensure_patched(source):
    """Apply the reviewed patch only to its exact baseline; verify idempotently."""
    patches = Path(__file__).parent / 'native/patches'
    manifest = json.loads((patches/'manifest.json').read_text())
    root = Path(source)/'src/impl/vamp'
    # Check every file before mutating any source.
    pending = []
    for name, entry in manifest.items():
        actual = hashlib.sha256((root/name).read_bytes()).hexdigest()
        if actual == entry['after']:
            continue
        if actual != entry['before']:
            raise RuntimeError(f'Unsupported VAMP source: {name}; expected reviewed baseline or patched hash')
        pending.append((name, entry))
    for name, entry in pending:
        subprocess.run(['patch', '--batch', '--forward', str(root/name), str(patches/entry['patch'])], check=True)
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != entry['after']:
            raise RuntimeError(f'VAMP patch verification failed: {name}')
    return manifest


def _compact_debug_collisions(code):
    """Keep debug collision reports ordered without thousands of repeated leaves.

    Production scalar/SIMD kernels are deliberately not compacted: dynamic pair
    indexing regresses their query performance. The debug-only traversal retains
    its original hierarchy, pair order, arithmetic and reported sphere indices.
    """
    pattern = re.compile(
        r'if\s*\(sphere_sphere_self_collision<decltype\(x\[0\]\)>\('
        r'(?P<args>y\[\d+\s*\](?:,\s*y\[\d+\s*\]){7})\)\)\s*\{\s*'
        r'output.second.emplace_back\((?P<a>\d+),\s*(?P<b>\d+)\);\s*\}')
    groups = []
    for match in pattern.finditer(code):
        if groups and not code[groups[-1][-1].end():match.start()].strip():
            groups[-1].append(match)
        else:
            groups.append([match])
    parts, cursor = [], 0
    for group in groups:
        if len(group) < 4:
            continue
        pairs = []
        for match in group:
            indices = [int(v) for v in re.findall(r'\d+', match['args'])]
            a, b = indices[0], indices[4]
            if indices != [a, a+1, a+2, a+3, b, b+1, b+2, b+3]:
                raise ValueError('Unsupported nonconsecutive Cricket sphere coordinates')
            if (int(match['a']), int(match['b'])) != (a//4, b//4):
                raise ValueError('Cricket debug sphere identity differs from coordinate index')
            pairs.append((a, b))
        table = ','.join('{' + f'{a},{b}' + '}' for a, b in pairs)
        args = ','.join(f'y[pair[{side}]+{offset}]' for side in (0, 1) for offset in range(4))
        parts.append(code[cursor:group[0].start()])
        parts.append('{\nstatic constexpr std::array<std::array<std::size_t,2>,'
                     + str(len(pairs)) + '> collision_pairs = {{' + table + '}};\n'
                     + 'for (const auto &pair : collision_pairs) {\n'
                     + f'if (sphere_sphere_self_collision<decltype(x[0])>({args}))\n'
                     + 'output.second.emplace_back(pair[0]/4, pair[1]/4);\n}\n}')
        cursor = group[-1].end()
    parts.append(code[cursor:])
    return ''.join(parts)


def _attachment_policy(code, ignored_links):
    """Omit only named attachment/link blocks before emitting both kernels."""
    ignored = set(ignored_links)
    if not ignored:
        return code
    edits = []
    for match in re.finditer(r'// Attachment vs\. ([^\r\n]+)', code):
        if match[1].strip() not in ignored:
            continue
        start = match.end()
        opening = code.index('{', start)
        if not re.fullmatch(r'\s*if\s*\(attachment_sphere_collision[^;{}]+', code[start:opening]):
            raise ValueError('Unsupported Cricket attachment/link block')
        end, depth = opening + 1, 1
        while depth:
            depth += (code[end] == '{') - (code[end] == '}')
            end += 1
        edits.append((match.start(), end))
    for start, end in reversed(edits):
        code = code[:start] + code[end:]
    return code


def mask_header(source, *, attachment_ignored_links=()):
    """Translate checked Cricket boolean kernels to per-configuration masks.

    Original headers and their publication hashes stay untouched. This build-only
    transformation preserves the configured collision pairs and hierarchy predicates, and
    rejects unexpected control flow instead of silently omitting it.
    """
    code = _attachment_policy(Path(source).read_text(), attachment_ignored_links)
    for name in ('fkcc', 'fkcc_attach'):
        match = re.search(r'static inline bool '+name+r'\(', code)
        if match is None:
            raise ValueError(f'Missing supported Cricket kernel: {name}')
        opening = code.index('{', match.end())
        depth, end = 1, opening+1
        while depth:
            depth += (code[end] == '{') - (code[end] == '}')
            end += 1
        body = code[opening+1:end-1]
        predicates = ('sphere_sphere_self_collision', 'sphere_environment_in_collision',
                      'attachment_environment_collision', 'attachment_sphere_collision')
        names = ('sphere_sphere_self_collision_mask', 'sphere_environment_collision_mask',
                 'attachment_environment_collision_mask', 'attachment_sphere_collision_mask')
        def rewrite(text, active='all', level=0):
            result, cursor = [], 0
            while True:
                found = re.search(r'\bif\s*\(', text[cursor:])
                if not found:
                    result.append(text[cursor:]); break
                start = cursor+found.start(); p = cursor+found.end(); balance=1; q=p
                while balance:
                    balance += (text[q]=='(')-(text[q]==')'); q+=1
                condition=text[p:q-1]
                if not any(condition.strip().startswith(n+'(') or condition.strip().startswith(n+'<') for n in predicates):
                    raise ValueError(f'Unsupported Cricket branch: {condition[:100]}')
                for old,new in zip(predicates,names):
                    condition=condition.replace(old,new)
                b=text.index('{',q); e=b+1; balance=1
                if text[q:b].strip() not in ('','[[unlikely]]'):
                    raise ValueError('Unsupported Cricket branch annotation')
                while balance:
                    balance+=(text[e]=='{')-(text[e]=='}');e+=1
                inner=text[b+1:e-1]
                result.append(text[cursor:start])
                if inner.strip()=='return false;':
                    result.append(f'valid = valid & ~({active} & ({condition}));\n')
                else:
                    lane=f'active_{level}'
                    result.append('{\n'+f'auto {lane} = {active} & ({condition}) & valid;\nif (!{lane}.none()) {{\n'+rewrite(inner,lane,level+1)+'\n}\n}')
                cursor=e
            return ''.join(result)
        body=rewrite(body)
        if body.count('return true;')!=1 or 'return false;' in body:
            raise ValueError('Unsupported Cricket return structure')
        body=body.replace('return true;','return valid;')
        signature=code[match.start():opening].replace('static inline bool '+name, 'static inline FloatVector<rake> '+name+'_mask')
        replacement=signature+'{\nconst auto all = FloatVector<rake>(0.F) == 0.F;\nauto valid = all;\n'+body+'}\n'
        # Preserve upstream aggregate control flow for planners and scalar calls.
        original = code[match.start():end]
        code=code[:match.start()]+original+'\n    template <std::size_t rake>\n'+replacement+code[end:]
    return _compact_debug_collisions(code)


def generate_model(source, header_name, *, attachment_ignored_links=()):
    """Emit one declaration header and independently compiled AVX2 kernels.

    These files are private to the native Python build. The published Cricket
    header remains generic and unchanged. The Python binding's rake is eight;
    one explicit instantiation is shared by all planners and LockedModel.
    """
    code = mask_header(source, attachment_ignored_links=attachment_ignored_links)
    robot = re.search(r'\bstruct\s+(\w+)\s*\{', code)
    if robot is None:
        raise ValueError('Missing Cricket robot class')
    class_name = robot[1]
    sources = {}
    for name in ('fkcc_debug', 'fkcc', 'fkcc_attach', 'fkcc_mask', 'fkcc_attach_mask'):
        pattern = (r'template\s*<std::size_t rake>\s*'
                   r'static inline (?P<result>auto|bool|FloatVector<rake>) ' + name + r'\(')
        match = re.search(pattern, code)
        if match is None:
            raise ValueError(f'Missing supported Cricket kernel: {name}')
        opening = code.index('{', match.end())
        end, depth = opening+1, 1
        while depth:
            depth += (code[end] == '{') - (code[end] == '}')
            end += 1
        signature = code[match.start():opening]
        definition = (signature.replace('static inline ', '')
                      .replace(name+'(', class_name+'::'+name+'('))
        params = ('const vamp::collision::Environment<FloatVector<8>> &, '
                  f'const {class_name}::ConfigurationBlock<8> &')
        result = match['result'].replace('<rake>', '<8>')
        trailing = f' -> {class_name}::Debug' if result == 'auto' else ''
        explicit = f'template {result} {class_name}::{name}<8>({params}) noexcept{trailing};'
        sources[name] = (f'#include "{header_name}"\nnamespace vamp::robots {{\n'
                         + definition + code[opening:end] + '\n' + explicit + '\n}\n')
        code = code[:match.start()] + signature.replace('static inline ', 'static ') + ';\n' + code[end:]
    if class_name == "FR3RealRobot":
        # Compile each existing guarded link pair as a separate function.
        # The order and expressions inside the guards remain unchanged.
        for name, body in sources.items():
            if name == "fkcc_debug":
                continue
            starts = [x.start() for x in re.finditer(r"^// fr3v2_1_.* vs\. fr3v2_1_",body,re.M)]
            end = body.index("// attaching at") if "attach" in name else body.rindex("return ")
            assert starts and end > starts[-1]
            for i, j in reversed(list(zip(starts, starts[1:]+[end]))):
                part = body[i:j]
                assert part.count("{") == part.count("}")
                if name.endswith("mask"):
                    block = "[&]() __attribute__((noinline)) {\n"+part+"\n}();\n"
                else:
                    block = "if (![&]() __attribute__((noinline)) {\n"+part+"\nreturn true; }()) return false;\n"
                body = body[:i] + block + body[j:]
            sources[name] = body
    return code, sources
