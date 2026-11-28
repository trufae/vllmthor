"""Collect alternate-input execution examples for the four Pocket Mai behavior tasks."""

import argparse
import json
from pathlib import Path
import tempfile
import time

from check_behavior_claims import build_list_probe, build_sdb_probe, LIST_TRACE, run
from pmai_claim_benchmark import REPOS, TRANSFER


SDB = r'''#include <sdb/sdb.h>
#include <stdio.h>
#include <string.h>
int main(int argc, char **argv) {
    if (argc != 2) return 1;
    Sdb *db = sdb_new0();
    if (!strcmp(argv[1], "negative")) {
        sdb_set(db, "items", "41,52,63", 0);
        char *item = sdb_array_get(db, "items", -1, NULL);
        if (!item) return 1;
        printf("stored=41,52,63 idx=-1 sdb_array_get=%s sdb_array_get_num=%llu\n",
            item, (unsigned long long)sdb_array_get_num(db, "items", -1, NULL));
        free(item);
    } else if (!strcmp(argv[1], "transfer")) {
        sdb_set(db, "items", "17,28,39,50", 0);
        char *two = sdb_array_get(db, "items", -2, NULL);
        char *five = sdb_array_get(db, "items", -5, NULL);
        if (!two) return 1;
        printf("{\"string_minus_two\":\"%s\",\"number_minus_two\":%llu,", two,
            (unsigned long long)sdb_array_get_num(db, "items", -2, NULL));
        printf("\"null_at_minus_five\":%s,", five ? "false" : "true");
        printf("\"number_minus_five\":%llu}\n", (unsigned long long)sdb_array_get_num(db, "items", -5, NULL));
        free(two);
        free(five);
    } else if (!strcmp(argv[1], "stack")) {
        ut32 cas = 0;
        sdb_array_push(db, "stack", "pear", 0);
        sdb_array_push(db, "stack", "plum", 0);
        printf("push pear, push plum: stored=%s\n", sdb_const_get(db, "stack", NULL));
        char *item = sdb_array_pop(db, "stack", NULL);
        if (!item) return 1;
        printf("sdb_array_pop=%s remaining=%s\n", item, sdb_const_get(db, "stack", NULL));
        free(item);
        ut64 result = sdb_array_pop_num(db, "absent-example", &cas);
        printf("sdb_array_pop_num on absent-example=%llu cas_after=%u\n", (unsigned long long)result, cas);
    } else return 1;
    sdb_free(db);
    return 0;
}
'''

LIST = LIST_TRACE + r'''int main(int argc, char **argv) {
    if (argc != 2) return 1;
    if (!strcmp(argv[1], "sort")) {
        const int sizes[] = {23, 26};
        for (int i = 0; i < 2; i++) {
            char keys[26][4];
            RList *list = r_list_new();
            for (int j = 0; j < sizes[i]; j++) {
                snprintf(keys[j], sizeof(keys[j]), "%02d", sizes[i] - j);
                r_list_append(list, keys[j]);
            }
            selected = NULL;
            r_list_sort_with_user(list, compare, NULL);
            if (!selected) return 1;
            printf("r_list_sort_with_user length=%d entered=%s\n", sizes[i], selected);
            r_list_free(list);
        }
    } else if (!strcmp(argv[1], "transfer")) {
        RList *list = r_list_new();
        r_list_append(list, "P");
        RListIter *q = r_list_append(list, "Q");
        r_list_append(list, "R");
        r_list_append(list, "S");
        list->sorted = true;
        r_list_iter_to_top(list, list->tail);
        bool after_tail = list->sorted;
        r_list_iter_to_top(list, q);
        printf("{\"sorted_after_tail\":%s,\"order_after_middle\":\"", after_tail ? "true" : "false");
        for (RListIter *i = list->head; i; i = i->n) printf("%s", (char *)i->data);
        printf("\",\"sorted_after_middle\":%s,\"length\":%d}\n", list->sorted ? "true" : "false", list->length);
        r_list_free(list);
    } else if (!strcmp(argv[1], "move")) {
        RList *list = r_list_new();
        r_list_append(list, "K");
        r_list_append(list, "L");
        r_list_append(list, "M");
        r_list_append(list, "N");
        list->sorted = true;
        r_list_iter_to_top(list, list->head);
        printf("sorted K,L,M,N after r_list_iter_to_top(K): head=%s tail=%s sorted=%d length=%d\n",
            (char *)list->head->data, (char *)list->tail->data, (int)list->sorted, (int)list->length);
        r_list_free(list);
    } else return 1;
    return 0;
}
'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--repo-root", type=Path, default=Path.home() / "prg")
    args = p.parse_args()
    report = dict(builds={}, cases={}, transfer_validation={})
    for repo, program, cases in (("sdb", SDB, ("sdb-stack", "sdb-negative")),
                                 ("radare2", LIST, ("r2-sort", "r2-move"))):
        revision = REPOS[repo][0]
        with tempfile.TemporaryDirectory(prefix="light-examples-") as temp:
            root = Path(temp)
            started = time.perf_counter()
            if repo == "sdb":
                commands = build_sdb_probe(args.repo_root / repo, revision, root, program)
            else:
                _, commands = build_list_probe(args.repo_root / repo, revision, root, program)
            report["builds"][repo] = dict(revision=revision, program=program, commands=commands,
                                          seconds=time.perf_counter() - started)
            for case in cases:
                command = ["./probe", case.split("-")[1]]
                started = time.perf_counter()
                stdout = run(command, root)
                report["cases"][case] = dict(repo=repo, revision=revision, command=command,
                                             stdout=stdout, seconds=time.perf_counter() - started)
            case, _, _, expected, _ = next(row for row in TRANSFER if row[1] == repo)
            command = ["./probe", "transfer"]
            actual = json.loads(run(command, root))
            if actual != expected:
                raise ValueError(f"Compiled {repo} transfer values differ from the grader: {actual}")
            report["transfer_validation"][case] = dict(command=command, actual=actual)
            report["cases"][case] = report["cases"][cases[-1]]
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
