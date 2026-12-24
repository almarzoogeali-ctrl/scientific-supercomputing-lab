"""Entry point. No arguments opens the interface.

  hardware             print the detected hardware
  run TASK [k=v ...]   run one task and export it; out=FOLDER sets the output folder, preset="NAME" picks a model
  demo [FOLDER]        run every demonstration in demos/demos.json and export the results
  validate [FILE]      run the numerical validation and write the report
  benchmark [FILE]     run the benchmark and write the report
  selftest FILE        used on the packaged program: checks imports, one job of each kind, export and the interface
"""
import json
import multiprocessing
import sys
import time
from pathlib import Path


def _run(task_id, params, out, stem):
    from .export import WRITERS
    from .jobs import Context
    from .registry import TASKS
    t = TASKS[task_id]
    p = t.defaults()
    if "preset" in params:
        p.update(t.presets[params["preset"]])
    p.update({k: v for k, v in params.items() if k != "preset"})
    res = t.run(p, Context())
    out.mkdir(parents=True, exist_ok=True)
    for ext, write in WRITERS.items():
        write(res, dict(title=t.title, params=p), out / (stem + ext))
    return res


def demo(out):
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).parents[1]))
    for d in json.loads((root / "demos" / "demos.json").read_text(encoding="utf-8")):
        a = time.perf_counter()
        res = _run(d["task"], d["params"], out, d["name"])
        print(f"{d['name']}: {time.perf_counter() - a:.1f} s")
        for k in d["show"]:
            print(f"    {k}: {res.metrics[k][0]:.4g} {res.metrics[k][1]}")


def selftest(path):
    """Never leaves a dialog open: any failure is written to the file and returned as exit code 1."""
    import traceback
    try:
        return _selftest(path)
    except Exception:
        Path(path).write_text(traceback.format_exc() + "SELFTEST FAILED\n", encoding="utf-8")
        return 1


def _selftest(path):
    """Runs through the real job manager, so worker processes are exercised too."""
    import os
    import tempfile
    os.environ["SSL_DATA"] = tempfile.mkdtemp(prefix="ssl_selftest_")
    from PySide6.QtWidgets import QApplication
    from . import app, export
    lines, ok = [], True
    errors = []
    sys.excepthook = lambda *e: errors.append(repr(e[1]))  # exceptions inside Qt callbacks
    q = QApplication.instance() or QApplication(sys.argv[:1])
    w = app.Window()
    w.show()
    small = dict(beat={}, sweep=dict(sweep_n=8), oxygen={}, network=dict(cycles=4), tube3d=dict(n=16, length=3, device="cpu"),
                 cavity=dict(n=32), channel=dict(n=24), vessel=dict(nr=3, nt=20), cantilever={}, poisson=dict(n=24), ball=dict(n=20, device="cpu"),
                 uncertainty=dict(n=60), sobol=dict(log2n=5), estimate={}, surrogate=dict(n=60))
    for t, over in small.items():
        w.nav.setCurrentItem(w.items[t])
        w.forms[t].set(over)
        w.run()
        j = w.jobs.jobs[-1]
        end = time.time() + 240
        while j.status in ("running", "queued") and time.time() < end:
            q.processEvents()
            time.sleep(0.02)
        good = j.status == "done" and w.shown is j
        if good and w.results.res.volume:
            good = isinstance(w.results.widget(2), app.View3D) or not app.opengl_ok()
            w.results.setCurrentIndex(2)
            q.processEvents()
        if good:
            for ext, write in export.WRITERS.items():
                f = Path(os.environ["SSL_DATA"]) / f"{t}{ext}"
                write(w.results.res, j.info, f)
                good &= f.stat().st_size > 100
        ok &= good
        lines.append(f"{'ok' if good else 'FAIL'} {t} {j.status} {'' if j.status == 'done' else j.message}")
    for k in ("#jobs", "#compare", "#hardware"):
        w.nav.setCurrentItem(w.items[k])
        q.processEvents()
    w.toggle_theme()
    w.toggle_theme()
    w.read_hardware()
    lines.append(f"OpenGL for the 3D view: {'yes' if app.opengl_ok() else 'no'}")
    lines.append(f"monitor: {w.mini.text()!r}")
    w.jobs.shutdown()
    w.close()
    lines += [f"FAIL interface error: {e}" for e in errors]
    ok &= not errors
    lines.append("SELFTEST PASSED" if ok else "SELFTEST FAILED")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if ok else 1


def main(argv):
    cmd, args = (argv[0], argv[1:]) if argv else ("gui", [])
    if cmd == "gui":
        from .app import main as gui
        return gui()
    if cmd == "selftest":
        return selftest(args[0])
    from .jobs import Context
    if cmd == "hardware":
        from . import hardware
        for k, v in hardware.describe():
            print(f"{k}: {v}")
    elif cmd == "run":
        from .registry import TASKS
        kv = dict(a.split("=", 1) for a in args[1:])
        out = Path(kv.pop("out", "."))
        kinds = {p.key: p.kind for p in TASKS[args[0]].params}
        conv = {"number": float, "int": int, "bool": lambda s: s.lower() in ("1", "true", "yes")}
        res = _run(args[0], {k: conv.get(kinds.get(k), str)(v) for k, v in kv.items()}, out, args[0])
        for k, (v, u) in res.metrics.items():
            print(f"{k}: {v:.6g} {u}")
    elif cmd == "demo":
        demo(Path(args[0] if args else "demo_results"))
    elif cmd == "validate":
        from . import validation
        rows = validation.run_all(Context())
        Path(args[0] if args else "VALIDATION_REPORT.md").write_text(validation.report(rows), encoding="utf-8")
        return int(any(r[6] == "FAIL" for r in rows))
    elif cmd == "benchmark":
        from . import benchmarks
        Path(args[0] if args else "BENCHMARK_REPORT.md").write_text(benchmarks.report(*benchmarks.run_all(Context())), encoding="utf-8")
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main(sys.argv[1:]))
