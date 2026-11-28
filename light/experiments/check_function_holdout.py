"""Validate the reserved whole-function questions by executing both pinned implementations."""

import argparse
import json
from pathlib import Path
import tempfile

from check_behavior_claims import build_list_probe, build_sdb_probe, run
from pmai_claim_benchmark import FUNCTION_HOLDOUT, REPOS


SDB = r'''#include <sdb/sdb.h>
#include <stdio.h>
int main(void) {
    Sdb *db = sdb_new0();
    if (!db || !sdb_set(db, "items", "oak,ash", 0) || !sdb_array_set(db, "items", 4, "elm", 0)) return 1;
    printf("{\"after_set\":\"%s\",", sdb_const_get(db, "items", NULL));
    if (!sdb_array_unset(db, "items", 1, 0)) return 1;
    printf("\"after_unset\":\"%s\",\"size\":%d,\"length\":%d}\n",
        sdb_const_get(db, "items", NULL), sdb_array_size(db, "items"), sdb_array_length(db, "items"));
    sdb_free(db);
    return 0;
}
'''

LIST = r'''#include <r_util.h>
#include <stdio.h>
int main(void) {
    RList *dest = r_list_new(), *second = r_list_new();
    if (!dest || !second) return 1;
    r_list_append(second, "B");
    r_list_append(second, "D");
    r_list_append(second, "F");
    dest->sorted = true;
    if (!r_list_join(dest, second)) return 1;
    printf("{\"sorted_after_join\":%s,", dest->sorted ? "true" : "false");
    r_list_reverse(dest);
    printf("\"order_after_reverse\":\"");
    for (RListIter *it = dest->head; it; it = it->n) printf("%s", (char *)it->data);
    printf("\",\"sorted_after_reverse\":%s,", dest->sorted ? "true" : "false");
    printf("\"second_join\":%d}\n", r_list_join(dest, second));
    r_list_free(second);
    r_list_free(dest);
    return 0;
}
'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--repo-root", type=Path, default=Path.home() / "prg")
    args = p.parse_args()
    report = {}
    for name, repo, _, expected, _ in FUNCTION_HOLDOUT:
        revision = REPOS[repo][0]
        with tempfile.TemporaryDirectory(prefix="light-function-holdout-") as temp:
            root = Path(temp)
            if repo == "sdb":
                program = SDB
                commands = build_sdb_probe(args.repo_root / repo, revision, root, program)
            else:
                program = LIST
                _, commands = build_list_probe(args.repo_root / repo, revision, root, program)
            stdout = run(["./probe"], root)
        actual = json.loads(stdout)
        if actual != expected:
            raise ValueError(f"{name}: expected fields disagree with independent execution: {actual}")
        report[name] = dict(revision=revision, source=program, commands=[*commands, ["./probe"]],
                            stdout=stdout, actual=actual)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
