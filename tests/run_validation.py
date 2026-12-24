"""Runs every validation check, writes reports/VALIDATION_REPORT.md, exits 1 on failure."""
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from ssl_lab import validation

rows = validation.run_all()
for r in rows:
    print(f"{r[6]:5s} {r[0]:22s} {r[1][:62]:62s} {r[3] if r[3] is None else format(r[3], '.3g')} (limit {r[4]}) {r[5]} [{r[7]:.1f}s]")
out = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "reports" / "VALIDATION_REPORT.md"
out.write_text(validation.report(rows), encoding="utf-8")
sys.exit(any(r[6] == "FAIL" for r in rows))
