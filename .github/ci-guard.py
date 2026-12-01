#!/usr/bin/env python3
"""ci-guard: fail CI when workflow hygiene is violated. Stdlib only. Usage: ci-guard.py [repo-dir]
Rules: pin (3rd-party actions at 40-hex SHA + '# version' comment), perms (permissions on every workflow/job, no write-all),
prt (pull_request_target must not check out PR head), secrets (every secrets.X except GITHUB_TOKEN listed with a reason in
.github/ci-secrets.txt, 'NAME: reason'), install (npm ci --ignore-scripts, cargo --locked, yarn/pnpm frozen, no bare npm install),
age (.npmrc min-release-age beside every lockfile).
Exceptions: .github/ci-guard.allow lines '<rule> <path-substring> <reason>' (a reason is mandatory)."""
import re, sys, pathlib
root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else '.').resolve()
gh = root / '.github'
errs = []
allow = []
af = gh / 'ci-guard.allow'
if af.exists():
    for l in af.read_text().splitlines():
        l = l.strip()
        if l and not l.startswith('#'):
            p = l.split(None, 2)
            if len(p) == 3: allow.append(p)
            else: errs.append(f'ci-guard.allow: line without rule/path/reason: {l}')
def bad(rule, f, n, msg):
    rel = str(f.relative_to(root))
    if any(a[0] == rule and a[1] in rel for a in allow): return
    errs.append(f'{rel}:{n}: [{rule}] {msg}')
files = sorted(p for p in list((gh / 'workflows').glob('*.yml')) + list((gh / 'workflows').glob('*.yaml')) + list((gh / 'actions').rglob('action.yml')) + list((gh / 'actions').rglob('action.yaml')) if p.is_file()) if gh.exists() else []
SHA = re.compile(r'[0-9a-f]{40}')
secrets_used = {}
for f in files:
    text = f.read_text(); lines = text.split('\n')
    is_wf = f.parent.name == 'workflows'
    code = [(i + 1, re.sub(r'(^|\s)#.*$', '', l)) for i, l in enumerate(lines)]
    if is_wf:
        top = any(re.match(r'permissions:', l) for _, l in code)
        jobs_perm = False
        if not top:
            jobs = [i for i, l in code if re.match(r'  [A-Za-z0-9_-]+:\s*$', l)]
            seg = text.split('\njobs:', 1)[-1]
            names = re.findall(r'^  ([A-Za-z0-9_-]+):\s*$', seg, re.M)
            blocks = re.split(r'^  [A-Za-z0-9_-]+:\s*$', seg, flags=re.M)[1:]
            jobs_perm = bool(names) and all(re.search(r'^    permissions:', b, re.M) for b in blocks)
            if not jobs_perm: bad('perms', f, 1, 'no top-level permissions: and not every job sets its own')
        for n, l in code:
            if re.search(r'permissions:\s*write-all', l): bad('perms', f, n, 'write-all')
        if re.search(r'\bpull_request_target\b', '\n'.join(l for _, l in code)):
            for n, l in code:
                if re.search(r'ref:\s*.*(pull_request\.head|head_ref|head\.sha|head\.ref)', l): bad('prt', f, n, 'pull_request_target checks out PR head')
    for n, l in code:
        m = re.match(r'\s*-?\s*uses:\s*([^\s]+)', l)
        if m:
            u = m.group(1).strip('"\'')
            if u.startswith('./') or u.startswith('docker://'):
                if u.startswith('docker://') and '@sha256:' not in u: bad('pin', f, n, f'{u} not pinned by digest')
            else:
                ref = u.split('@', 1)[1] if '@' in u else ''
                if not SHA.fullmatch(ref): bad('pin', f, n, f'{u} not pinned to a full commit SHA')
                elif not re.search(r'#\s*\S', lines[n - 1]): bad('pin', f, n, f'{u} has no "# version" comment')
        for s in re.findall(r'secrets\.([A-Za-z0-9_]+)', l):
            secrets_used.setdefault(s, f'{f.relative_to(root)}:{n}')
        if re.search(r'\bnpm\s+(i|install)\s*(&&|;|$|--(?!ignore-scripts$)\S+\s*$)', l): bad('install', f, n, 'bare npm install; use npm ci')
        if re.search(r'\bnpm\s+ci\b', l) and '--ignore-scripts' not in l: bad('install', f, n, 'npm ci without --ignore-scripts')
        if re.search(r'\bcargo\s+(build|test|check|clippy|run|install|publish|bench|doc|package|metadata)\b', l) and not re.search(r'--locked|--frozen', l) and not re.search(r'cargo\s+install\s+\S+@|cargo\s+install\s+--git', l):
            if 'cargo install' in l and '--locked' not in l: bad('install', f, n, 'cargo install without --locked')
            elif 'cargo install' not in l: bad('install', f, n, 'cargo without --locked')
        if re.search(r'\byarn\s+install\b', l) and '--frozen-lockfile' not in l and '--immutable' not in l: bad('install', f, n, 'yarn install without --frozen-lockfile')
        if re.search(r'\bpnpm\s+(i|install)\b', l) and '--frozen-lockfile' not in l: bad('install', f, n, 'pnpm install without --frozen-lockfile')
sf = gh / 'ci-secrets.txt'
listed = set()
if sf.exists():
    for l in sf.read_text().splitlines():
        m = re.match(r'([A-Za-z0-9_]+):\s*(\S.*)', l.strip())
        if m: listed.add(m.group(1))
for s, where in secrets_used.items():
    if s != 'GITHUB_TOKEN' and s not in listed and not any(a[0] == 'secrets' and a[1] in where for a in allow):
        errs.append(f'{where}: [secrets] stored secret {s} not listed with a reason in .github/ci-secrets.txt')
lock = [p for p in root.rglob('package-lock.json') if 'node_modules' not in p.parts] + list(root.rglob('pnpm-lock.yaml')) + list(root.rglob('yarn.lock'))
lock = [p for p in lock if 'node_modules' not in p.parts and '.git' not in p.parts]
for lf in lock:
    npmrc = lf.parent / '.npmrc'
    if not (npmrc.exists() and re.search(r'^\s*min-release-age\s*=', npmrc.read_text(), re.M)) and not any(a[0] == 'age' and a[1] in str(lf.parent.relative_to(root)) for a in allow):
        errs.append(f'{lf.parent.relative_to(root)}/.npmrc: [age] lockfile present but no min-release-age= beside it')
if errs:
    print(f'ci-guard: {len(errs)} violation(s)'); print('\n'.join(errs[:60])); sys.exit(1)
print(f'ci-guard: ok ({len(files)} files)')
