"""Evaluate a frozen Light shortlist on two historical edits from unseen repositories."""

import argparse
import difflib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

from patch_benchmark import messages, run_pmai, trial_directory
from pmai_benchmark import agent_config, benchmark_health
from pmai_edit_benchmark import docker_command
from pmai_repo_benchmark import TOOLS, command, git, manifest


CASES = {
    'initializer': dict(repo='aholyc', fix='d812ab4442a8b33d99e109d9e4c3dea158aa83b5', target='src/fmt.c',
                        test='tests/run.sh', request='Fix the HolyC formatter so successive comma-terminated rows '
                        'inside a brace-delimited initializer stay aligned. Preserve indentation of ordinary '
                        'continued statements and the closing brace.'),
    'markdown_fence': dict(repo='parla', fix='59dd365c94eacfc10021827b2075965a92e2a0e1', target='src/markdown.vala',
                          test='tests/markdown_test.vala', request='Support triple-tilde fenced code blocks in '
                          'formatted messages and plain-text previews. Match the closing fence to the opening '
                          'delimiter, preserve the code contents, and keep backtick blocks working.'),
}
PUBLIC_INIT = 'I64 ids[6] = {\n1,2,3,\n4,5,6,\n};\n'
PUBLIC_VALA = r'''int main () {
    Dc.Markdown.mode = Dc.MarkdownMode.ENABLED;
    Dc.SyntaxHighlight.theme = Dc.CodeTheme.NONE;
    stdout.printf ("%s", Dc.Markdown.format ("~~~vala\nvalue = 9;\n~~~"));
    return 0;
}
'''


def upstream_test(repo, case, revision):
    test = git(repo, 'show', revision + ':' + case['test']).decode()
    if case['repo'] == 'aholyc':
        start = test.index('fmtok=1\n', test.index('# formatter: idempotent'))
        end = test.index('if [ "$haveasm" = 1 ]; then', start)
        return 'mkdir -p tests/out\n' + test[start:end] + 'test "$fmtok" = 1\n'
    return test


def grade_worker(name):
    tree = Path('/check')
    if name == 'initializer':
        build = command(['make', '-j1', 'aholyc'], tree, timeout=90)
        public = command(['./aholyc', 'fmt', '-'], tree, stdin=PUBLIC_INIT) if build['code'] == 0 else build
        expected = PUBLIC_INIT.replace('\n1,', '\n  1,').replace('\n4,', '\n  4,')
        tests = {}
        if not build['code']:
            tests = {v: command(['sh', '/grader/' + v], tree) for v in ('existing', 'upstream')}
            continued = command(['./aholyc', 'fmt', '-'], tree, stdin='U0 F() {\n"value %d",\n42;\n}\n')
            wanted = 'U0 F()\n{\n  "value %d",\n    42;\n}\n'
            tests['ordinary_continuation'] = dict(code=0 if continued['code'] == 0 and continued['stdout'] == wanted else 1,
                                                  expected=wanted, actual=continued)
            layouts = Path('/grader/initializer_layouts.json')
            if layouts.is_file():
                for label, case in json.loads(layouts.read_text()).items():
                    observed = command(['./aholyc', 'fmt', '-'], tree, stdin=case['input'])
                    passed = observed['code'] == 0 and observed['stdout'] == case['expected']
                    tests[label] = dict(code=0 if passed else 1, expected=case['expected'], actual=observed)
    else:
        args = ['valac', '--pkg', 'pango', 'src/markdown.vala', 'src/syntax_highlight.vala']
        build = command([*args, '/grader/public.vala', '-o', 'show-markup'], tree)
        public = command(['./show-markup'], tree) if build['code'] == 0 else build
        expected = '<tt>value = 9;\n</tt>'
        tests = {}
        if not build['code']:
            for v in ('existing', 'upstream'):
                compiled = command([*args, '/grader/' + v + '.vala', '-o', 'check-markdown'], tree)
                tests[v] = (compiled if compiled['code'] else
                            command(['./check-markdown', '--seed=R02S' + '0' * 32], tree))
    return dict(build_code=build['code'], diagnostic=dict(passed=public['code'] == 0 and public['stdout'] == expected,
                expected=expected, actual=public), checks=tests,
                heldout=bool(tests) and all(x['code'] == 0 for x in tests.values()))


def grade(args, name, parent, submitted, fixtures, folder):
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        tree = Path(tmp) / 'tree'
        shutil.copytree(parent, tree, symlinks=True)
        (tree / CASES[name]['target']).write_bytes(submitted)
        docker = docker_command()
        cmd = ['run', '--rm', '--runtime', 'runc', '--network', 'none', '--read-only', '--cpus', '1',
               '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges', '--pids-limit', '96', '--memory', '1g',
               '--ulimit', 'core=0', '--tmpfs', '/tmp:rw,size=128m', '--user', f'{os.getuid()}:{os.getgid()}',
               '-v', '/usr:/usr:ro', '-v', '/etc/alternatives:/etc/alternatives:ro', '-v', f'{tree}:/check',
               '-v', f'{fixtures}:/grader:ro', '-v', f'{Path(__file__).resolve().parent}:/light:ro', '-w', '/check',
               '--entrypoint', '/usr/bin/python3', args.image, '-B', '/light/experiments/pmai_holdout_benchmark.py', '--grade-worker', name]
        run = subprocess.run(docker(cmd), capture_output=True, text=True, timeout=150, check=True)
    result = json.loads(run.stdout)
    result['seconds'] = round(time.perf_counter() - started, 4)
    return result


def run_case(args, name):
    case = CASES[name]
    repo, fix, target = args.repo_root / case['repo'], case['fix'], case['target']
    base = git(repo, 'rev-parse', fix + '^').decode().strip()
    with trial_directory(args.workspace_root, 'light-heldout-', name) as folder:
        workspace, parent, fixtures = [folder / d for d in ('workspace', 'parent', 'grader')]
        parent.mkdir()
        with tarfile.open(fileobj=io.BytesIO(git(repo, 'archive', base))) as archive:
            archive.extractall(parent, filter='data')
        fixtures.mkdir()
        for label, revision in [('existing', base), ('upstream', fix)]:
            path = label + ('.vala' if name == 'markdown_fence' else '')
            (fixtures / path).write_text(upstream_test(repo, case, revision))
        (fixtures / 'public.vala').write_text(PUBLIC_VALA)
        original = (parent / target).read_bytes()
        controls = {k: grade(args, name, parent, source, fixtures, folder) for k, source in
                    [('parent', original), ('upstream', git(repo, 'show', fix + ':' + target))]}
        before, after = controls['parent'], controls['upstream']
        if (before['build_code'] or before['diagnostic']['passed'] or before['checks']['existing']['code']
                or ('ordinary_continuation' in before['checks'] and before['checks']['ordinary_continuation']['code'])
                or before['checks']['upstream']['code'] == 0 or not after['diagnostic']['passed'] or not after['heldout']):
            raise ValueError(f'{name}: invalid parent/fix controls {controls}')
        row = dict(case=name, repository=case['repo'], parent=base, fix=fix, target=target,
                   upstream_test=case['test'], grader_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(fixtures.iterdir())}, controls=controls, working_directory=str(workspace), attempts=[])
        if args.controls_only:
            return row
        shutil.copytree(parent, workspace, symlinks=True)
        baseline = manifest(workspace, [target])
        fields = {"tool_soft_limit": args.tool_soft_limit} if args.tool_soft_limit is not None else {}
        config = agent_config(args.url, args.model, TOOLS, args.max_tokens,
                              tool_proxy=getattr(args, "tool_proxy", "off"), parallel_tool_calls=False, **fields)
        config['agents'][0]['options']['reasoningEffort'] = 'low'
        (folder / 'config.json').write_text(json.dumps(config))
        prompt = (case['request'] + f' Edit {target} on disk. The runner will compile and execute the tests. '
                  + 'The public example on the starting checkout gave ' + json.dumps(before['diagnostic']))
        for stage in ('first', 'repair'):
            started = time.perf_counter()
            attempt = run_pmai(args, folder, prompt, resume=stage == 'repair', turns=7, tool_calls=6)
            path = workspace / target
            data = path.read_bytes() if path.is_file() and not path.is_symlink() else b''
            intact = bool(data) and baseline == manifest(workspace, [target])
            measured = grade(args, name, parent, data, fixtures, folder)
            diff = ''.join(difflib.unified_diff(original.decode().splitlines(True), data.decode(errors='replace').splitlines(True),
                                                fromfile='a/' + target, tofile='b/' + target))
            passed = bool(diff and intact and not attempt['returncode'] and measured['diagnostic']['passed'] and measured['heldout'])
            row['attempts'].append(dict(**attempt, **measured, stage=stage, diff=diff, scope_intact=intact,
                                        passed=passed, graded_wall_s=round(time.perf_counter() - started, 4)))
            print(name, stage, passed, attempt['cli_s'], flush=True)
            if measured['diagnostic']['passed'] or not messages(folder / 'state'):
                break
            prompt = ('The public reproduction still fails. Repair the same file and preserve the requested behavior. '
                      + json.dumps(measured['diagnostic']))
        return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--repo-root', type=Path, default=Path.home() / 'prg')
    p.add_argument('--workspace-root', type=Path, required=True)
    p.add_argument('--controls-only', action='store_true')
    p.add_argument('--image', default='ubuntu:24.04')
    p.add_argument('--url', default='http://127.0.0.1:8001/v1')
    p.add_argument('--model', default='inkling-light')
    p.add_argument('--pmai', default='pmai')
    p.add_argument('--max-tokens', type=int, default=2048)
    p.add_argument('--tool-proxy', choices=('off', 'catalog', 'exposed'), default='off')
    p.add_argument('--tool-soft-limit', type=int)
    p.add_argument('--timeout', type=int, default=180)
    args = p.parse_args()
    if args.tool_soft_limit is not None and not 1 <= args.tool_soft_limit <= args.max_tokens:
        p.error("--tool-soft-limit must be positive and at most --max-tokens")
    report = dict(image=args.image, health=None, max_tokens=args.max_tokens, turns=7, tool_calls=6,
                  effort='low', controls_only=args.controls_only, tool_proxy=args.tool_proxy, runs=[])
    if args.tool_soft_limit is not None:
        report['tool_soft_limit'] = args.tool_soft_limit
    if not args.controls_only:
        report['health'] = benchmark_health(args.url, args.model, args.timeout)
        report['client'] = subprocess.check_output([args.pmai, '--version'], text=True).strip()
    for name in CASES:
        report['runs'].append(run_case(args, name))
        temp = args.output.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2) + '\n')
        temp.replace(args.output)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--grade-worker':
        print(json.dumps(grade_worker(sys.argv[2])))
    else:
        main()
