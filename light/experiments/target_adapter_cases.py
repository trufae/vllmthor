"""Build checked, repository-disjoint edit and test-status examples for target adaptation."""

import argparse
import difflib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile


SWIFT_TEST = '''import Foundation
let inputs = ["abc", "日本", "e\u0301", "🙂", "🕳", "🗑", "🗑\ufe0f", "🈚"]
let expected = [3, 4, 1, 2, 1, 1, 2, 2]
let actual = inputs.map { MarkdownDisplayWidth.width(of: $0) }
print("widths", actual)
exit(actual == expected ? 0 : 1)
'''
GO_TEST = '''package vectordb
import "testing"
func TestDistinctDocuments(t *testing.T) {
    db := NewVectorDB(16)
    db.Insert("first document")
    db.Insert("first document")
    db.Insert("second document")
    hits := db.Query("first document", 2)
    t.Logf("size=%d hits=%q", db.Size, hits)
    if db.Size != 2 || len(hits) != 2 || hits[0] == hits[1] { t.Fail() }
}
'''
CASES = [
    ("emoji-width","pmai","7490d161198cef1051a296328b34f60c6c4f0008","MaiCore/Sources/MaiMarkdown",
     "MarkdownStyledText.swift","Fix terminal display width for text-default emoji. Preserve wide ideographs and emoji presentation."),
    ("unique-docs","mai","d7b0318af45e54ba6d57b3bf1f587d11309f2c6a","src/vdb/vectordb",
     "db.go","Make repeated insertion of the same document idempotent and return distinct nearest documents."),
]


def git(repo,*args):
    return subprocess.check_output(["git","-C",repo,*args])


def execute(argv,cwd):
    env={**os.environ,"GOPROXY":"off","GOSUMDB":"off","GOMAXPROCS":"2"}
    r=subprocess.run(argv,cwd=cwd,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180)
    return dict(command=[str(a) for a in argv],exit_code=r.returncode,output=r.stdout[-2400:])


def regression(case,root,swift):
    if case=="emoji-width":
        (root/"main.swift").write_text(SWIFT_TEST)
        compiled=execute([swift,"-whole-module-optimization","-num-threads","1",*sorted(p.name for p in root.glob("*.swift")),
                          "-o","width-check"],root)
        if compiled["exit_code"]:
            raise RuntimeError(compiled["output"])
        return execute(["./width-check"],root)
    (root/"adapter_case_test.go").write_text(GO_TEST)
    return execute(["go","test","-p=1","-count=1","-run","^TestDistinctDocuments$","-v","."],root)


def patch_arguments(path, old, new):
    left, right = old.splitlines(True), new.splitlines(True)
    groups = difflib.SequenceMatcher(None, left, right, autojunk=False).get_grouped_opcodes(2)
    staged = old
    edits = []
    for group in groups:
        find = "".join(left[group[0][1]:group[-1][2]])
        replace = "".join(right[group[0][3]:group[-1][4]])
        if not find or staged.count(find) != 1:
            raise ValueError("Training edit must uniquely match the preceding file state")
        edits.append(dict(path=path, find=find, replace=replace))
        staged = staged.replace(find, replace, 1)
    if staged != new:
        raise ValueError("Training edit did not reproduce the checked upstream file")
    return dict(edits=edits)


def build(args,case,repo_name,fix,directory,target,task):
    repo=args.repo_root/repo_name
    parent=git(repo,"rev-parse",fix+"^").decode().strip()
    path=directory+"/"+target
    old=git(repo,"show",parent+":"+path).decode()
    new=git(repo,"show",fix+":"+path).decode()
    with tempfile.TemporaryDirectory(prefix="light-target-example-") as temp:
        root=Path(temp)
        with tarfile.open(fileobj=io.BytesIO(git(repo,"archive",parent,directory))) as tar:
            tar.extractall(root,filter="data")
        base=root/directory
        before=regression(case,base,args.swift)
        (base/target).write_text(new)
        after=regression(case,base,args.swift)
    if not before["exit_code"] or after["exit_code"] or (case=="unique-docs" and "TestDistinctDocuments" not in before["output"]):
        raise RuntimeError(f"{case} controls failed to split: {before} {after}")
    patch="".join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),"a/"+path,"b/"+path))
    return dict(case=case,repo=repo_name,parent=parent,fix=fix,path=path,task=task,patch=patch,
                tool_arguments=patch_arguments(path,old,new),
                original=old,regression=SWIFT_TEST if case=="emoji-width" else GO_TEST,before=before,after=after)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--repo-root",type=Path,default=Path.home()/"prg")
    p.add_argument("--swift",default=shutil.which("swiftc") or "/opt/swift-6.4/usr/bin/swiftc")
    args=p.parse_args()
    cases=[]
    for fixture in CASES:
        cases.append(build(args,*fixture))
        print(cases[-1]["case"],cases[-1]["before"]["exit_code"],cases[-1]["after"]["exit_code"],flush=True)
    args.output.write_text(json.dumps(dict(cases=cases),indent=2)+"\n")
