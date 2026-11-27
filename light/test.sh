 curl -fsS http://127.0.0.1:8001/generate --json '{"prompt":"Write a Python function that sorts a list.","chat":false,"max_tokens":512,"ignore_eos":true,"unchecked":511,"check_tokens":0,"repair_passes":0}' -w '\n%{time_total}\n' | jq -s '{tokens:.[0].completion_tokens,seconds:.[1],tokens_per_second:(.[0].completion_tokens/.[1]| round)}'

 curl -fsS http://127.0.0.1:8001/generate --json '{"prompt":"Write a Python function that sorts a list.","chat":false,"max_tokens":512,"ignore_eos":true,"unchecked":511,"check_tokens":0,"repair_passes":0}' | jq -r .text
