#!/usr/bin/env bash
# Rebuild the self-hosted web fonts in quartz/static/fonts.
#
#   Iosevka           Latin / Greek / math / symbols  (from the local Iosevka TTCs)
#   Noto Sans Mono CJK SC  Chinese glyphs actually used by content/ (plus common
#                     Chinese punctuation), extracted from the system Noto CJK.
#
# Run this after adding notes with Chinese characters the site hasn't used yet;
# characters outside the subset fall back to the visitor's system CJK font.
#
# Requires: python3, fontTools (pyftsubset), brotli.
# Override the font locations with IOSEVKA_DIR / NOTO_DIR if yours differ.

set -euo pipefail
cd "$(dirname "$0")/.."

IOSEVKA_DIR="${IOSEVKA_DIR:-$HOME/.local/share/fonts}"
NOTO_DIR="${NOTO_DIR:-/usr/share/fonts/opentype/noto}"
OUT="quartz/static/fonts"
CHARS="$(mktemp)"
trap 'rm -f "$CHARS"' EXIT

mkdir -p "$OUT"

python3 - "$CHARS" <<'PY'
import glob, os, sys
chars = set()
root = "content"
for p in glob.glob(os.path.join(root, "**", "*.md"), recursive=True):
    try:
        chars |= set(open(p, encoding="utf-8").read())
    except Exception:
        pass
    chars |= set(os.path.basename(p))
# common Chinese punctuation so new prose mostly stays in the same face
chars |= set("，。、；：？！（）【】《》“”‘’—…·「」『』　")
cjk = sorted({c for c in chars if ord(c) > 0x7F})
open(sys.argv[1], "w", encoding="utf-8").write("".join(cjk))
print(f"{len(cjk)} non-ASCII characters")
PY

LATIN="U+0020-007E,U+00A0-024F,U+0370-03FF,U+2000-206F,U+2190-21FF,U+2200-22FF,U+2500-257F"

subset() { # ttc face input-spec output
  pyftsubset "$1" --font-number="$2" "$3" --flavor=woff2 \
    --layout-features='*' --output-file="$4"
}

# Iosevka: face 0 = upright, face 3 = italic in each TTC
subset "$IOSEVKA_DIR/SGr-Iosevka-Regular.ttc" 0 "--unicodes=$LATIN" "$OUT/iosevka-400.woff2"
subset "$IOSEVKA_DIR/SGr-Iosevka-Regular.ttc" 3 "--unicodes=$LATIN" "$OUT/iosevka-400-italic.woff2"
subset "$IOSEVKA_DIR/SGr-Iosevka-SemiBold.ttc" 0 "--unicodes=$LATIN" "$OUT/iosevka-600.woff2"
subset "$IOSEVKA_DIR/SGr-Iosevka-Bold.ttc" 0 "--unicodes=$LATIN" "$OUT/iosevka-700.woff2"

# Noto Sans Mono CJK SC: face 7 in the system Noto CJK collections
subset "$NOTO_DIR/NotoSansCJK-Regular.ttc" 7 "--text-file=$CHARS" "$OUT/noto-sans-mono-cjk-sc-400.woff2"
subset "$NOTO_DIR/NotoSansCJK-Bold.ttc" 7 "--text-file=$CHARS" "$OUT/noto-sans-mono-cjk-sc-700.woff2"

ls -lh "$OUT"
