#!/usr/bin/env bash
cd "$(dirname "$0")"
python3 parse_z8brppl.py /tmp/rel0463_p1_partC_out/Z8BRPPL.BIN >/dev/null
rc=$?
echo "parser_exit=$rc"
