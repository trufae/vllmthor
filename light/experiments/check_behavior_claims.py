"""Execute the four held-out sdb and radare2 behavior questions against their pinned sources."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
import tempfile

from pmai_claim_benchmark import BEHAVIOR, REPOS


SDB = r'''#include <sdb/sdb.h>
#include <stdio.h>
int main(void) {
    Sdb *db = sdb_new0();
    ut32 cas = 0;
    ut64 empty = sdb_array_pop_num(db, "missing", &cas);
    sdb_set(db, "a", "11,22,33", 0);
    char *str = sdb_array_get(db, "a", -1, 0);
    ut64 number = sdb_array_get_num(db, "a", -1, 0);
    printf("empty=%llu cas=%u str=%s number=%llu\n",
        (unsigned long long)empty, cas, str, (unsigned long long)number);
    bool correct = empty == UT64_MAX && cas == UT32_MAX;
    free(str);
    sdb_free(db);
    return !correct;
}
'''

LIST_TRACE = r'''#include <r_util.h>
#include <stdio.h>
#include <string.h>
static const char *selected;
void __cyg_profile_func_enter(void *fn, void *caller) {
    if (fn == (void *)r_list_merge_sort_with_user) selected = "r_list_merge_sort_with_user";
    if (fn == (void *)r_list_insertion_sort_with_user) selected = "r_list_insertion_sort_with_user";
}
void __cyg_profile_func_exit(void *fn, void *caller) {}
static int compare(const void *a, const void *b, void *user) {
    return strcmp(a, b);
}
'''
LIST = LIST_TRACE + r'''int main(void) {
    for (int count = 24; count <= 25; count++) {
        char keys[25][4];
        RList *list = r_list_new();
        for (int i = 0; i < count; i++) {
            snprintf(keys[i], sizeof(keys[i]), "%02d", count - i);
            r_list_append(list, keys[i]);
        }
        selected = NULL;
        r_list_sort_with_user(list, compare, NULL);
        if (!selected || strcmp(list->head->data, "01") || list->length != count) return 1;
        printf("at_%d=%s\n", count, selected);
        r_list_free(list);
    }
    RList *list = r_list_new();
    r_list_append(list, "A");
    r_list_append(list, "B");
    r_list_append(list, "C");
    list->sorted = true;
    r_list_iter_to_top(list, list->head);
    printf("head=%s tail=%s sorted=%d length=%d\n",
        (char *)list->head->data, (char *)list->tail->data, (int)list->sorted, (int)list->length);
    r_list_free(list);
    return 0;
}
'''


def run(command, root):
    proc = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=120)
    if proc.returncode:
        raise RuntimeError(f"{shlex.join(command)}\n{proc.stderr[-1500:]}\n{proc.stdout[-500:]}")
    return proc.stdout


def build_sdb_probe(repo, revision, root, program):
    archive = subprocess.check_output(["git", "-C", repo, "archive", revision])
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(root, filter="data")
    (root / "probe.c").write_text(program)
    build = ["make", "-j1"]
    compile_cmd = ["cc", "-Iinclude", "probe.c", "src/libsdb.a", "-o", "probe"]
    run(build, root)
    run(compile_cmd, root)
    return [build, compile_cmd]


def sdb_probe(repo, revision, root):
    commands = build_sdb_probe(repo, revision, root, SDB)
    lines = run(["./probe"], root)
    pre = run(["cc", "-E", "-P", "-Iinclude", "src/array.c"], root)
    fields = dict(item.split("=") for item in lines.split())
    code = (root / "src/array.c").read_text()
    bodies = {}
    for name in ("sdb_array_get", "sdb_array_get_num", "sdb_array_pop_num"):
        body = re.search(rf"^SDB_API [^\n]*?\b{name}\([^\n]*\)\s*\{{.*?^\}}", code, re.M | re.S)
        if body is None:
            raise ValueError(f"Missing source body for {name}")
        bodies[name] = body.group()
    # The question asks about explicit normalization. Different return values alone cannot establish it.
    normalize = r"if\s*\(idx < 0\)\s*\{[^}]*?\bsdb_alen\s*\(str\);.*?idx\s*\+=\s*alen;"
    sentinel_cas = re.search(r"\*cas\s*=\s*(\w+_MAX)\s*;", bodies["sdb_array_pop_num"])
    sentinel_result = re.search(r"return\s+(\w+_MAX)\s*;", bodies["sdb_array_pop_num"])
    if not sentinel_cas or not sentinel_result:
        raise ValueError("Missing empty-stack sentinel macros")
    helpers = {}
    for name in ("push", "pop"):
        match = re.search(rf"\bsdb_array_{name}\([^{{;]+\)\s*{{\s*return\s+(\w+)\s*\(", pre)
        if not match:
            raise ValueError(f"Missing compiled sdb_array_{name} body")
        helpers[name + "_impl"] = match[1]
    actual = {
        "sdb-stack": dict(**helpers, empty_result=sentinel_result[1], empty_cas=sentinel_cas[1]),
        "sdb-negative": dict(string_value=fields["str"], number_value=int(fields["number"]),
                             string_normalizes=bool(re.search(normalize, bodies["sdb_array_get"], re.S)),
                             number_normalizes=bool(re.search(normalize, bodies["sdb_array_get_num"], re.S))),
    }
    return dict(source=SDB, checked_functions=bodies, commands=[*commands, ["./probe"]],
                stdout=lines, actual=actual)


def build_list_probe(repo, revision, root, program):
    source = subprocess.check_output(["git", "-C", repo, "show", revision + ":libr/util/list.c"])
    (root / "list.c").write_bytes(source)
    (root / "probe.c").write_text(program)
    cflags = shlex.split(run(["pkg-config", "--cflags", "r_util"], root))
    libs = shlex.split(run(["pkg-config", "--libs", "r_util"], root))
    compile_cmd = ["cc", "-O1", "-finstrument-functions", *cflags, "-c", "list.c", "-o", "list.o"]
    link_cmd = ["cc", *cflags, "probe.c", "list.o", *libs, "-o", "probe"]
    run(compile_cmd, root)
    run(link_cmd, root)
    return source, [compile_cmd, link_cmd]


def list_probe(repo, revision, root):
    source, commands = build_list_probe(repo, revision, root, LIST)
    lines = run(["./probe"], root)
    fields = dict(item.split("=") for item in lines.split())
    cutoff = int(re.search(rb"^#define MERGE_LIMIT (\d+)$", source, re.M)[1])
    actual = {
        "r2-sort": dict(at_24=fields["at_24"], at_25=fields["at_25"], cutoff=cutoff,
                        merge_at_cutoff=fields["at_" + str(cutoff)] == "r_list_merge_sort_with_user"),
        "r2-move": dict(head=fields["head"], tail=fields["tail"], sorted=bool(int(fields["sorted"])),
                        length=int(fields["length"])),
    }
    return dict(source=LIST, list_sha256=hashlib.sha256(source).hexdigest(),
                commands=[*commands, ["./probe"]], stdout=lines, actual=actual)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--repo-root", type=Path, default=Path.home() / "prg")
    args = p.parse_args()
    report = {}
    for repo, probe in (("sdb", sdb_probe), ("radare2", list_probe)):
        revision = REPOS[repo][0]
        with tempfile.TemporaryDirectory(prefix="light-behavior-") as tmp:
            result = probe(args.repo_root / repo, revision, Path(tmp))
        expected = {name: truth for name, project, _, truth, _ in BEHAVIOR if project == repo}
        if result["actual"] != expected:
            raise ValueError(f"{repo} behavior oracle differs from the Pocket Mai grader: {result['actual']}")
        report[repo] = dict(revision=revision, **result)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
