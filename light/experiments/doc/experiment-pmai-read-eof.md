# Explicit end-of-file receipts for Pocket Mai reads

The second 84-section TOML edit in each of three stock/candidate/stock kernel runs returned the entire correct file, then claimed the read exceeded 32,768 bytes and its tail was missing. The pinned file is 3,460 bytes and ends at node 83. All three answers supplied the expected edit through that final node. The narrative caused three strict failures. [Opening stock answers](../results/source-gate-stock-open-toml.json) · [Candidate answers](../results/source-gate-n128k64-toml.json)

In 11 earlier result files for this same fixture, 20/28 replies met the strict contract and 28/28 contained the exact requested TOML inside one block. The eight strict failures all added commentary. Four made a contradicted claim about the source size or missing tail, two expressed uncertainty, and two added a conditional caveat. The conditional comments are counted separately from factual errors. The audit deduplicates model completion IDs. These runs repeatedly edit the same file. [All 28 grades and the visible comments](../results/pmai-toml-answer-audit.json) · [Independent file grader](../audit_file_replies.py)

On a local provider the installed and newer Swift clients each read exactly that file at the same path. At a 32,768-byte cap both clients delivered all 3,460 bytes inside a 3,495-byte tool result with a closing file tag. At a 1,024-byte cap both produced a partial result with an explicit continuation at offset 1024. The two builds agreed byte for byte in each condition. Swift appends a partial-read notice when the tool has a next offset. A completed read ends with the closing file tag. [Four actual CLI reads](../results/pmai-toml-read-limits.json) · [Reproduction](../check_pmai_read_limits.py)

The live experiment tests two additions to the provider-facing result after the closing tag. One says the read reached EOF. The other also gives bytes returned and total file size. The relay marks a result only if it is a response to `files_read` and its body contains exactly the whole known fixture. Partial reads and other tools pass through untouched. The model chooses all tools and generates each answer. For each setting record how many requests actually contained a complete read and which received the addition. The test uses ordinary replies as opening and closing controls, a 3,460-byte TOML file with one requested change and the complete-file acr clone-depth regression. Score exact replies, extracted file contents, unsupported truncation claims, repair cost, tokens and wall time. [Live relay and task runner](../pmai_read_receipt_benchmark.py)

```sh
python3 light/experiments/pmai_read_receipt_benchmark.py /tmp/eof-toml.json --mode eof --case toml --workspace /tmp/84-section-fixture
python3 light/experiments/pmai_read_receipt_benchmark.py /tmp/eof-acr.json --mode eof --case acr --workspace /tmp/acr-edits
```

## 84-section edit through Pocket Mai

All eight agents requested `workers.toml` with `max_bytes=32768`. The relay verified every byte of the original before considering an EOF marker, and the file on disk stayed unchanged. All eight returned the exact edit in a single code block. The two ordinary controls together produced three false claims that the 3,460-byte source exceeded the read allowance and its tail was missing. Those three replies failed the strict task. Both EOF treatments produced four strict passes in four runs with zero such claims. These are repeated model runs on one file.

| Receipt, two attempts per row | Strict passes | False truncation claims | Total CLI s | Output tokens | Output tok/CLI s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary opening | 1/2 | 1 | 23.10 | 4,026 | 174.31 |
| End-of-file marker | 2/2 | 0 | 12.50 | 3,573 | 285.94 |
| Marker with byte count | 2/2 | 0 | 18.64 | 3,892 | 208.75 |
| Ordinary closing | 0/2 | 2 | 21.76 | 4,104 | 188.59 |

The short marker had the best measured latency among the two candidates with equal quality. The separate acr transfer measures whether it also helps an independently tested complete shell script. [Opening](../results/read-receipt-toml-open.json) · [EOF](../results/read-receipt-toml-eof.json) · [Byte count](../results/read-receipt-toml-bytes.json) · [Closing](../results/read-receipt-toml-close.json)


For a Swift implementation, `MaiStandardTools/FileTools.swift` already has the structured `offset`, `nextOffset`, `totalBytes` and `truncated` fields on byte-window reads. Add the short receipt outside the file text when a plain-text read starts at zero, reaches its total byte count and reports no truncation. Keep the existing next-offset notice for a partial page. A nonzero offset can reach EOF without containing the beginning of the file. The harness checks exact received bytes as an independent reference.

## Transfer to a historical acr patch

The short EOF marker produced a complete, directly usable shell script on the first answer in **17.85 CLI s**. The public and held-out regressions both passed. The opening ordinary agent returned a correct script with disallowed surrounding prose twice. The closing ordinary agent did that on its first reply and returned the script alone after a repair, in 66.09 CLI s total. Every extractable script in all four arms independently passed the executable checks. The observed benefit on acr was getting a usable first reply in the requested format. [All request digests, code checks and measured costs](../results/read-receipt-live-comparison.json)

| Read result | First / eventual strict pass | Total CLI s | Output tokens | Output tok/CLI s | Requests bearing the marker |
| --- | --- | ---: | ---: | ---: | ---: |
| Ordinary opening | No / no | 56.29 | 5,237 | 93.04 | 0 |
| Short EOF | Yes / yes | 17.85 | 1,728 | 96.81 | 5 |
| EOF and byte counts | No / no | 51.75 | 3,694 | 71.38 | 4 |
| Ordinary closing | No / yes | 66.09 | 5,344 | 80.86 | 0 |

The longer marker’s first answer contained a passing script with extra prose. Its repair exhausted its 2,048-token turn without supplying a complete block. All four arms independently obtained the entire 2,054-byte pinned script. The repeat appearances of the marker in later requests refer to the same original read. The short marker therefore won on both the tuning fixture and this one real transfer. Across the three tasks per arm it passed 3/3 on the first answer, versus 1/3 and 0/3 in the ordinary controls. Pilot the short receipt for confirmed complete plain-text reads. The measured sample covers one file format fixture and one repository bug. [Opening](../results/read-receipt-acr-open.json) · [Short EOF](../results/read-receipt-acr-eof.json) · [EOF with bytes](../results/read-receipt-acr-bytes.json) · [Closing](../results/read-receipt-acr-close.json)
