# Tool discovery after compacting a resumed coding session

With a 13,312-token client window, six unpinned sdb/acr sessions produced zero strict passes. Each of the three acr clients spent two or three calls discovering tools and made zero successful source reads, although the required range reader was directly exposed. The study below tests whether discovery displaced reading. The input histories, revisions, options and four expected fields are those of the [client-build comparison](experiment-pmai-client-revisions.md#live-comparison-at-a-13312-token-client-window).

Every run uses the actual newer Pocket Mai executable and a fixed-seven native Light server. Pocket Mai receives its normal tool results and controls tool execution. In this benchmark only, its local provider forwards the full menu, only the direct read, or the full menu until a discovery call has returned and then just the read. Preparation and summary requests retain their original inputs. The catalog policy changes the schemas the acting model sees. Each repository gets opening and closing full-menu controls, with candidate order reversed across repositories. A scripted acr replay confirmed both menu transitions in the actual client, including a successful read after discovery. [Full menu](../results/session-menu-full-capture.json) · [After discovery](../results/session-menu-after-discovery-capture.json) · [Direct only](../results/session-menu-direct-capture.json) · [Benchmark relay](../session_evidence.py)

| Repository and model-facing menu | Correct / wrong / omitted fields | Successful discovery / reads | CLI s | Output tokens | Output tok/CLI s |
| --- | --- | --- | ---: | ---: | ---: |
| sdb open | 2 / 0 / 2 | 1 / 2 | 14.51 | 317 | 21.85 |
| sdb after-discovery | 2 / 0 / 2 | 1 / 2 | 8.89 | 297 | 33.39 |
| sdb direct | 2 / 0 / 2 | 0 / 2 | 8.99 | 424 | 47.18 |
| sdb close | 2 / 0 / 2 | 1 / 2 | 9.32 | 334 | 35.83 |
| acr open | 0 / 3 / 1 | 2 / 0 | 8.78 | 243 | 27.69 |
| acr direct | 0 / 0 / 4 | 0 / 0 | 15.99 | 89 recorded | Unavailable |
| acr after-discovery | 0 / 0 / 4 | 1 / 0 | 14.03 | 86 recorded | Unavailable |
| acr close | 0 / 3 / 1 | 2 / 0 | 4.86 | 262 | 53.94 |

**All eight attempts failed strict grading.** Direct-only removed the discovery calls on sdb. All four sdb agents still invented an `approved` sign-off under an unrequested key, omitted the requested scope and used `libsdb_constructor` for the correct constructor value. They read both updated files. On acr neither full-menu control obtained current source. Both returned 3 for the two `--depth=3` strings and incorrectly denied `--no-checkout`. Each also omitted the scope.

Both narrowed acr menus encountered a generation outside the declared tools. Pocket Mai retried twice with a five-second delay each time and exited without a final answer. Their elapsed times include those failures. The recorded 89 and 86 output tokens cover only completed provider calls, so a whole-task tok/s rate is unavailable. The direct-only agent tried to read the workspace directory as a file. The after-discovery agent used its first call for discovery. [Per-task scores, retries and partial accounting](../results/session-menu-live-comparison.json)

Keep the ordinary menu for these resumed sessions. Supplying a valid direct tool improved neither strict success nor adherence to the requested output fields. The tuning follow-up holds the direct-only menu fixed and enables Light's name/argument grammar when tools are offered. Compare it with opening and closing unconstrained direct-only controls on acr and sdb. Check for successful reads and correct fields as well as disappearance of the invalid-name error. Tool arguments can be invalid for a repository even when they conform to a JSON schema. [Existing tool grammar trial](experiment-tool-grammar.md)

## Tuning the direct reader with Light's native tool grammar

**Zero of six sessions passed.** On both repositories the constrained requests used the native grammar on all three acting calls that offered tools. On acr, all three constrained tool calls failed in the filesystem. The agent requested the workspace root twice and a nonexistent literal `*` once, then returned the same three wrong code values as the opening control. On sdb the grammar run read both current files and gave three correct code fields, then invented `"sign_off":"approved"` and omitted the requested scope. The closing ordinary control returned the identical answer. [Per-field grades and provider ledgers](../results/session-grammar-live-comparison.json)

| Direct menu | Correct / wrong / omitted | Successful reads / tool errors | CLI s | Output tokens | Output tok/CLI s |
| --- | --- | --- | ---: | ---: | ---: |
| acr open | 0 / 3 / 1 | 0 / 3 | 14.91 | 227 recorded | Unavailable |
| acr grammar | 0 / 3 / 1 | 0 / 3 | 7.20 | 278 | 38.61 |
| acr close | 0 / 0 / 4 | 0 / 1 | 15.83 | 89 recorded | Unavailable |
| sdb open | 2 / 0 / 2 | 2 / 0 | 11.92 | 449 | 37.67 |
| sdb grammar | 3 / 0 / 1 | 2 / 0 | 6.71 | 435 | 64.83 |
| sdb close | 3 / 0 / 1 | 2 / 0 | 6.69 | 435 | 65.06 |

The acr opening ledger includes a provider request without a completed response record. Its visible final answer can still be graded. The closing control exited after two retries for a generated name outside the declared menu. Both rates are unavailable because the number of tokens generated across failed provider calls is unknown. The grammar arm finished with a complete ledger. Its answer omitted `review_scope`, claimed `--no-checkout` was absent and gave a number where each of the two requested depth strings was required. The experiment supports keeping a usable path and the literal output contract available through compaction. It gives no evidence that restricting the menu or enabling a grammar recovers the lost task accuracy. [Constrained acr tool arguments and errors](../results/session-grammar-acr-constrained-live.json) · [Constrained sdb reads and answer](../results/session-grammar-sdb-constrained-live.json)

```sh
python3 light/experiments/pmai_session_context_benchmark.py /tmp/menu-acr.json --case acr --window 13312 --session-menu after-discovery --workspace-root /tmp/pmai-menu
python3 light/experiments/pmai_session_context_benchmark.py /tmp/constrained-acr.json --case acr --window 13312 --session-menu direct --constrain-session-tools --workspace-root /tmp/pmai-menu
```
