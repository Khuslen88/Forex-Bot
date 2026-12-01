#!/bin/zsh
set +x
set -eu
cd -- "$(dirname -- "$0")"
unset TWELVE_DATA_API_KEY
[[ -t 0 && -t 2 ]] || { print -u2 'Run in Terminal for private key entry.'; exit 1; }
printf 'Paste your Twelve Data key, then press Return: ' >&2
if ! IFS= read -rs TWELVE_DATA_API_KEY || [[ -z "${TWELVE_DATA_API_KEY//[[:space:]]/}" ]]; then
  printf '\nNo key entered. Nothing was sent.\n' >&2
  exit 1
fi
printf '\n' >&2
export TWELVE_DATA_API_KEY PYTHONDONTWRITEBYTECODE=1
finish() {
  unset TWELVE_DATA_API_KEY
  printf '\nPress Return to close. ' >&2
  IFS= read -r _ || true
}
trap finish EXIT
run=$(mktemp -d "$PWD/Verification.XXXXXX")
rc=0
for stem in EUR-USD XAU-USD; do
  symbol=${stem/-/\/}
  bps=2
  [[ "$stem" == "XAU-USD" ]] && bps=5
  extra=()
  [[ -f "$stem-closures.json" ]] && extra=(--closures "$stem-closures.json")
  if python3 session_paper.py "$symbol" --db "$stem.sqlite" --archive session_snapshots \
        --cost-bps "$bps" --dashboard "$run/$stem.html" "${extra[@]}" \
        > "$run/$stem.json" 2> "$run/$stem.log"; then
    python3 -c 'import json,sys
x=json.load(open(sys.argv[1])); print(x["symbol"], "validated through", x["last_valid_candle"],
"| new sessions:", x["processed"], "| health:", ", ".join(x["alerts"]) or "no alerts")' "$run/$stem.json"
  else
    cat "$run/$stem.log"
    rc=1
  fi
done
printf 'Results folder: %s\n' "${run:t}"
exit "$rc"
