#!/usr/bin/env python3
"""A local web UI for the generator.

    python3 ui.py            # then http://127.0.0.1:8765

Served from the standard library on purpose. The point of the portability
work was to run the same on Windows and Linux, and a web front end already
does that for the display half; adding a GUI toolkit to reach the same place
would mean per-platform packaging for no gain. `http.server` is not a fast
server, but this one serves a single user on the loopback interface.

Two things shape the design:

Listing is header-only. diagnose.suggest() decodes the audio and runs onset
detection, which is a couple of seconds a song -- fine on demand, hopeless
across a library. Everything in the list comes from the .ssc header and the
`// stepgen-` markers already written there, so it is a file read per song.

Long work runs as a job. A build is minutes, mostly inside ffmpeg, so it goes
on a thread with a Progress object and the page polls for events. Polling
rather than server-sent events because a poll cannot be left half-open by a
sleeping laptop, and the cost at one client is nothing.
"""
import json
import math
import os
import re
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import paths
import progress as _progress
import review
import assets
import diagnose
import stepgen
from errors import StepgenError, Cancelled

HOST = "127.0.0.1"
PORT = 8765

MARKERS = re.compile(r"^// (stepgen-[a-z]+): (.*)$", re.M)
FIELD = re.compile(r"^#([A-Z]+):([^;]*);", re.M)


# ---------------------------------------------------------------- library ---

def packs():
    root = paths.songs_root()
    if not os.path.isdir(root):
        return []
    return sorted(d for d in os.listdir(root)
                  if os.path.isdir(os.path.join(root, d)))


def song_dir(pack, title):
    """Resolve a song folder, refusing anything outside the songs root.

    The pack and title arrive from a URL. Without this check a request for
    ../../ would read any file on the machine that happens to be called
    song.ssc -- a small hole, but the server is trivially reachable by
    anything else running on the same box.
    """
    root = os.path.abspath(paths.songs_root())
    out = os.path.abspath(os.path.join(root, pack, title))
    if os.path.commonpath([root, out]) != root:
        raise StepgenError("that is not a song in this library")
    return out


def summary(pack, title):
    """What the list shows. Header only -- no audio is touched."""
    path = os.path.join(song_dir(pack, title), "song.ssc")
    try:
        with open(path, encoding="utf-8") as fh:
            txt = fh.read().replace("\r", "")
    except OSError:
        return None
    head = txt.split("#NOTEDATA:;")[0]
    fields = dict(FIELD.findall(head))
    marks = dict(MARKERS.findall(txt))
    bpms = fields.get("BPMS", "")
    tempos = [float(p.split("=")[1]) for p in bpms.split(",") if "=" in p]
    fit = marks.get("stepgen-fit")
    return {
        "pack": pack, "title": title,
        "name": fields.get("TITLE", title).strip(),
        "artist": fields.get("ARTIST", "").strip(),
        "bpm": round(tempos[0], 2) if tempos else None,
        "tempo_map": len(tempos) > 1,
        "offset": fields.get("OFFSET", ""),
        # The transliterations go out with the list, not just the detail
        # panel: they are how someone who cannot type the original script
        # searches for the song, which is the whole reason they exist.
        "tt": fields.get("TITLETRANSLIT", "").strip(),
        "at": fields.get("ARTISTTRANSLIT", "").strip(),
        "fit": float(fit) if fit else None,
        "markers": marks,
        "difficulties": [
            {"name": m.group(1), "meter": int(m.group(2))}
            for m in re.finditer(r"#DIFFICULTY:([^;]*);\s*#METER:(\d+);", txt)
        ],
    }


def library():
    out = []
    for pack in packs():
        base = os.path.join(paths.songs_root(), pack)
        for title in sorted(os.listdir(base)):
            # song.ssc, not any .ssc: this lists what the generator made and
            # can rebuild. A reference pack's charts are named after the song
            # and are not ours to rechart.
            if os.path.exists(os.path.join(base, title, "song.ssc")):
                s = summary(pack, title)
                if s:
                    out.append(s)
    return out


def audio_span(d, txt, tempo, measures):
    """Where the chart ends and where the audio ends, on the source clock.

    `cut at` is a time in the original source, so undoing a cut means asking
    for an end at or past the end of the audio the folder still holds. That
    number is not otherwise anywhere on screen, and without it the only way to
    find it is guessing. Lengths come from the container header, so no audio
    is decoded here either.
    """
    m = re.search(r"^// stepgen-head: ([\d.]+)$", txt, re.M)
    head = float(m.group(1)) if m else 0.0
    # The master when a cut has been taken, so this is how long the song can
    # be made rather than how long it currently is. Rounded up: the number is
    # shown as the value to type into `cut at`, and one a fraction short would
    # quietly leave the tail out instead of restoring it.
    full = assets.full_length(d)
    return {"chart_end": round(tempo.t_of_beat(measures * 4) + head, 2),
            "audio_end": math.ceil(full + head) if full else None}


def detail(pack, title):
    """The full audit. Parses the chart; reads no audio beyond its length."""
    d = song_dir(pack, title)
    tempo, offset, charts = review.parse(os.path.join(d, "song.ssc"))
    out = []
    for diff, meter, measures in charts:
        a = review.audit(tempo, offset, diff, meter, measures)
        flags = []
        if a["notes"]:
            if a["balance"] < 0.45:
                flags.append("unbalanced")
            if a["tight_jumps"]:
                flags.append(f"{a['tight_jumps']} steps crowd a jump landing")
            if a["offbeat_runs"]:
                flags.append(f"{a['offbeat_runs']} runs start off-beat")
            if a["fast_dbl"]:
                flags.append(f"{a['fast_dbl']} leg switches at speed")
        out.append({
            "diff": diff, "meter": meter, "notes": a["notes"],
            "jumps": a["jumps"], "holds": a["holds"],
            "nps": round(a["nps"], 2), "peak_nps": round(a["peak_nps"], 2),
            "jack_pct": round(a["jack_pct"], 1),
            "balance": round(a["balance"], 2),
            "flags": flags, "problems": a["problems"][:5],
        })
    with open(os.path.join(d, "song.ssc"), encoding="utf-8") as fh:
        txt = fh.read().replace("\r", "")
    fields = dict(FIELD.findall(txt.split("#NOTEDATA:;")[0]))
    return {"summary": summary(pack, title), "charts": out,
            "span": audio_span(d, txt, tempo,
                               max((len(m) for _, _, m in charts), default=0)),
            "meta": {k: fields.get(k, "") for k in META_FIELDS}}


META_FIELDS = ("TITLE", "ARTIST", "TITLETRANSLIT", "ARTISTTRANSLIT")


def set_metadata(pack, title, values):
    """Rewrite the display fields of an existing song.

    The folder is deliberately left alone. Its name comes from safe_name() at
    build time and nothing reads it back -- StepMania shows #TITLE -- so
    renaming it would be a destructive operation offering nothing, and it
    would strand the cache entry under the old name.

    rechart() keeps the header verbatim, so an edit here survives every later
    rebuild.
    """
    d = song_dir(pack, title)
    path = os.path.join(d, "song.ssc")
    with open(path, encoding="utf-8") as fh:
        txt = fh.read()
    head, sep, rest = txt.partition("#NOTEDATA:;")
    if not sep:
        raise StepgenError("that song has no charts in it")
    for key in META_FIELDS:
        if key not in values:
            continue
        val = str(values[key]).strip()
        if ";" in val or "\n" in val:
            raise StepgenError(f"{key.lower()} cannot contain ; or a newline")
        pat = re.compile(rf"^#{key}:[^;]*;", re.M)
        if not pat.search(head):
            raise StepgenError(f"no #{key} field to change")
        head = pat.sub(f"#{key}:{val};", head, count=1)
    # newline="" so the file stays byte-identical in shape to what stepgen
    # writes; on Windows text mode would turn every \n into \r\n.
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(head + sep + rest)
    stepgen.clear_cache(os.path.basename(os.path.dirname(d)),
                        os.path.basename(d))
    return summary(pack, title)


# ------------------------------------------------------------------- jobs ---

class Job:
    """One long operation on a worker thread."""

    _next = 0
    _lock = threading.Lock()
    all = {}

    def __init__(self, label, fn):
        with Job._lock:
            Job._next += 1
            self.id = str(Job._next)
        self.label = label
        self.events = []
        self.status = "running"
        self.error = None
        self._cancel = threading.Event()
        self.progress = _progress.Progress(
            on_event=self._record, should_cancel=self._cancel.is_set)
        Job.all[self.id] = self
        self.thread = threading.Thread(target=self._run, args=(fn,), daemon=True)
        self.thread.start()

    def _record(self, ev):
        self.events.append(ev)

    def _run(self, fn):
        try:
            fn(self.progress)
            self.status = "done"
            self._record({"type": "progress", "stage": None, "fraction": 1.0,
                          "detail": "done"})
        except Cancelled:
            self.status = "cancelled"
            self._record({"type": "log", "message": "cancelled"})
        except StepgenError as e:
            self.status = "error"
            self.error = str(e)
            self._record({"type": "log", "message": f"error: {e}"})
        except Exception as e:                    # a bug, not bad input
            self.status = "error"
            self.error = f"{type(e).__name__}: {e}"
            self._record({"type": "log", "message": traceback.format_exc()})

    def cancel(self):
        self._cancel.set()

    def state(self, since=0):
        evs = self.events[since:]
        frac = 0.0
        for e in reversed(self.events):
            if "fraction" in e:
                frac = e["fraction"]
                break
        return {"id": self.id, "label": self.label, "status": self.status,
                "error": self.error, "cursor": len(self.events),
                "fraction": frac, "events": evs}


def job_rechart(pack, title, opts):
    d = song_dir(pack, title)
    # Parse the settings now rather than on the worker thread, so a mistyped
    # time comes back as a 400 the user sees immediately instead of a job
    # that starts, runs, and fails.
    args = rechart_args(opts)

    def run(prog):
        # rechart() drops the cache entry itself.
        stepgen.rechart(d, progress=prog, **args)
    return Job(f"rechart {title}", run)


def rechart_args(o):
    """Form fields -> rechart() keywords, reusing the CLI's own parsers so a
    time typed here means what it means on the command line."""
    out = {}
    if o.get("bpm_hint"):
        out["bpm_hint"] = float(o["bpm_hint"])
    if o.get("bpms"):
        out["bpms"] = stepgen.parse_bpms(o["bpms"])
    if o.get("cut"):
        out["cut"] = stepgen.parse_time(o["cut"])
    if o.get("shift") not in (None, ""):
        out["shift"] = float(o["shift"])
    if o.get("grid_scale"):
        out["grid_scale"] = float(o["grid_scale"])
    if o.get("max_chain") not in (None, ""):
        out["max_chain"] = int(o["max_chain"])
    if o.get("density") not in (None, ""):
        out["density"] = float(o["density"])
    if o.get("sections") is not None:
        out["sections"] = o["sections"]
    if o.get("starts_at") not in (None, ""):
        out["starts_at"] = (-1.0 if o["starts_at"] == "clear"
                            else stepgen.parse_time(o["starts_at"]))
    return out


def job_build(o):
    """A fresh build. Mirrors the --url/--audio branch of stepgen.main(),
    which is argparse-shaped and so cannot be called directly."""
    title = (o.get("title") or "").strip()
    artist = (o.get("artist") or "").strip()
    pack = (o.get("pack") or "").strip()
    src = (o.get("source") or "").strip()
    if not (title and artist and pack):
        raise StepgenError("title, artist and pack are all required")
    if not src:
        raise StepgenError("give a YouTube URL or a path to an audio file")
    outdir = os.path.join(paths.songs_root(), stepgen.safe_name(pack),
                          stepgen.safe_name(title))
    args = rechart_args(o)          # validate before the job starts
    # Nothing to clear on a first build, and a stored -1 would confuse the
    # rechart that reads it back.
    if args.get("starts_at", 0) < 0:
        del args["starts_at"]

    def run(prog):
        import tempfile
        import shutil
        tmp = None
        try:
            audio, art, video = src, None, None
            if src.startswith(("http://", "https://")):
                tmp = tempfile.mkdtemp(prefix="stepgen-")
                prog.begin("download")
                prog.note("  downloading...")
                audio, art = stepgen.download(
                    src, tmp, want_video=not o.get("novideo"))
                video = None if o.get("novideo") else audio
            elif not os.path.exists(audio):
                raise StepgenError(f"no such file: {audio}")
            stepgen.build(audio, outdir, title, artist, video_src=video,
                          art_src=art, source=src, progress=prog,
                          titletranslit=(o.get("titletranslit") or ""),
                          artisttranslit=(o.get("artisttranslit") or ""),
                          **args)
            stepgen.clear_cache(stepgen.safe_name(pack),
                                stepgen.safe_name(title))
        finally:
            if tmp:
                shutil.rmtree(tmp, ignore_errors=True)
    return Job(f"build {title}", run)


def job_check(pack, title):
    """diagnose.suggest(), which reads the audio, so it is a job."""
    d = song_dir(pack, title)

    def run(prog):
        prog.begin("checking")
        out, phase, fit = diagnose.suggest(d)
        prog.note(f"  {fit:.0%} of onsets on the grid, "
                  f"first note {phase:.2f} beats into its bar"
                  if phase is not None else "  checked")
        if not out:
            prog.note("  nothing worth flagging")
        for headline, command in out:
            prog.note(f"  * {headline}")
            if command:
                prog.note(f"      {command}")
    return Job(f"check {title}", run)


# ----------------------------------------------------------------- server ---

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass                      # the page polls; the default log is a flood

    # -- plumbing ---------------------------------------------------------

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False)
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except ValueError:
            raise StepgenError("could not read that request")

    # -- routes -----------------------------------------------------------

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path in ("/", "/index.html"):
                return self._send(200, PAGE, "text/html; charset=utf-8")
            if u.path == "/api/config":
                return self._send(200, {"paths": [{"label": k, "value": v}
                                                  for k, v in paths.describe()],
                                        "packs": packs()})
            if u.path == "/api/songs":
                return self._send(200, library())
            if u.path == "/api/song":
                return self._send(200, detail(q["pack"][0], q["title"][0]))
            if u.path == "/api/job":
                job = Job.all.get(q["id"][0])
                if not job:
                    return self._send(404, {"error": "no such job"})
                return self._send(200, job.state(int(q.get("since", [0])[0])))
            return self._send(404, {"error": "not found"})
        except StepgenError as e:
            return self._send(400, {"error": str(e)})
        except Exception as e:
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def do_POST(self):
        u = urlparse(self.path)
        try:
            body = self._body()
            if u.path == "/api/rechart":
                j = job_rechart(body["pack"], body["title"], body)
                return self._send(200, j.state())
            if u.path == "/api/build":
                return self._send(200, job_build(body).state())
            if u.path == "/api/check":
                j = job_check(body["pack"], body["title"])
                return self._send(200, j.state())
            if u.path == "/api/metadata":
                return self._send(200, set_metadata(
                    body["pack"], body["title"],
                    {k: body[k] for k in META_FIELDS if k in body}))
            if u.path == "/api/cancel":
                job = Job.all.get(body.get("id"))
                if job:
                    job.cancel()
                return self._send(200, {"ok": True})
            return self._send(404, {"error": "not found"})
        except StepgenError as e:
            return self._send(400, {"error": str(e)})
        except Exception as e:
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})


def serve(host=HOST, port=PORT, open_browser=True):
    srv = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}"
    print(f"  stepgen UI on {url}")
    print(f"  songs: {paths.songs_root()}")
    print("  ctrl-c to stop")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n  stopped.")
        srv.shutdown()


PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>stepgen</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#fff;--fg:#1a1a1a;--dim:#666;--line:#e2e2e2;--accent:#2f6feb;
      --warn:#b45309;--bad:#b91c1c;--ok:#15803d;--panel:#fafafa}
@media(prefers-color-scheme:dark){:root{--bg:#16181c;--fg:#e6e6e6;--dim:#9aa0a6;
      --line:#2c2f36;--accent:#6ea8fe;--warn:#f0b429;--bad:#f87171;--ok:#4ade80;
      --panel:#1c1f25}}
*{box-sizing:border-box}
html,body{height:100%}
/* The page is a fixed-height column: header and the activity footer stay put
   and only the middle scrolls. Activity used to sit after main, so a library
   of any size pushed the progress bar off the bottom of the screen -- which
   is exactly when you want to be looking at it. */
body{margin:0;font:14px/1.5 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
     background:var(--bg);color:var(--fg);display:flex;flex-direction:column}
header{padding:14px 18px;border-bottom:1px solid var(--line);display:flex;
       align-items:baseline;gap:14px;flex-wrap:wrap;flex:0 0 auto}
h1{font-size:16px;margin:0;font-weight:600}
.muted{color:var(--dim);font-size:12px}
main{display:grid;grid-template-columns:minmax(300px,1fr) minmax(340px,1.3fr);
     gap:0;align-items:start;flex:1 1 auto;overflow:auto;min-height:0}
@media(max-width:860px){main{grid-template-columns:1fr}}
section{padding:14px 18px;min-width:0}
section+section{border-left:1px solid var(--line)}
@media(max-width:860px){section+section{border-left:0;border-top:1px solid var(--line)}}
h2{font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:var(--dim);
   margin:0 0 10px;font-weight:600}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:4px 8px 4px 0;border-bottom:1px solid var(--line);
      white-space:nowrap}
th{color:var(--dim);font-weight:500;font-size:11px;text-transform:uppercase}
td.num,th.num{text-align:right}
.scroll{overflow-x:auto}
.songs{max-height:44vh;overflow:auto}
.song{display:flex;gap:8px;align-items:center;padding:6px 8px;border-radius:6px;
      cursor:pointer;border:1px solid transparent}
.song:hover{background:var(--panel)}
.song.sel{background:var(--panel);border-color:var(--line)}
.song .nm{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.song .bpm{color:var(--dim);font-variant-numeric:tabular-nums;font-size:12px;
           width:58px;text-align:right}
.song .fitcol{width:52px;text-align:right}
.song .tl{color:var(--dim);opacity:.75;font-size:12px}
.song.head{cursor:default;color:var(--dim);font-size:11px;text-transform:uppercase;
           letter-spacing:.06em;border-bottom:1px solid var(--line);border-radius:0;
           padding-bottom:4px;margin-bottom:2px}
.song.head:hover{background:none}
.pill{font-size:11px;padding:1px 6px;border-radius:999px;border:1px solid var(--line);
      color:var(--dim)}
.pill.warn{color:var(--warn);border-color:var(--warn)}
.pill.bad{color:var(--bad);border-color:var(--bad)}
button,.btn{font:inherit;padding:5px 11px;border-radius:6px;border:1px solid var(--line);
       background:var(--panel);color:var(--fg);cursor:pointer}
.btn{text-decoration:none;line-height:0;display:inline-flex;align-items:center;
     padding:5px 7px;color:var(--dim)}
.btn svg{width:16px;height:16px;fill:currentColor}
button:hover,.btn:hover{border-color:var(--accent)}
.btn:hover{color:var(--fg)}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff}
button.tab.on{background:var(--accent);border-color:var(--accent);color:#fff}
/* Both panels closed: give the whole width to the song being worked on. */
main.wide{grid-template-columns:1fr}
main.wide>#left{display:none}
button:disabled{opacity:.5;cursor:default}
input,select{font:inherit;padding:5px 8px;border-radius:6px;border:1px solid var(--line);
             background:var(--bg);color:var(--fg);width:100%;min-width:0}
label{display:block;font-size:11px;color:var(--dim);margin-bottom:3px}
label .req{color:var(--bad)}
.grid{display:grid;gap:8px 10px}
.g2{grid-template-columns:1fr 1fr}
.g3{grid-template-columns:1fr 1fr 1fr}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
pre{background:var(--panel);border:1px solid var(--line);border-radius:6px;
    padding:8px 10px;overflow:auto;max-height:20vh;font-size:12px;margin:0;
    white-space:pre-wrap;word-break:break-word}
footer{flex:0 0 auto;border-top:1px solid var(--line);background:var(--bg);
       padding:8px 18px 12px}
footer.collapsed #log{display:none}
.bar{height:6px;background:var(--panel);border-radius:999px;overflow:hidden;
     border:1px solid var(--line)}
.bar>i{display:block;height:100%;background:var(--accent);width:0;transition:width .2s}
details{margin-top:10px}summary{cursor:pointer;color:var(--dim);font-size:12px}
.err{color:var(--bad)}
.hint{font-size:11px;color:var(--dim);margin-top:2px}
</style></head><body>
<header>
  <h1>stepgen</h1>
  <span class="muted" id="where"></span>
  <span style="flex:1"></span>
  <button id="tab_lib" class="tab on">Library</button>
  <button id="tab_new" class="tab">New song</button>
  <button id="reload">refresh</button>
  <!-- The GitHub mark, inline: the page is served from loopback with no
       assets folder, and a remote icon would be the one thing on it that
       needs the internet. -->
  <a class="btn" href="https://github.com/Inggo/stepgen" target="_blank"
     rel="noopener" title="stepgen on GitHub" aria-label="stepgen on GitHub">
    <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0
      8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49
      -2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01
      -.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51
      -1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02
      .08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53
      -1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0
      3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0
      .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg>
  </a>
</header>
<main>
<section id="left">
<div id="librarypanel">
  <h2>Library <span class="muted" id="count"></span></h2>
  <div class="hint" style="margin:-6px 0 6px">songs stepgen built (reference packs are not listed)</div>
  <input id="filter" placeholder="filter by title, artist or transliteration">
  <div class="song head">
    <span class="nm">title — artist</span>
    <span class="bpm" title="beats per minute">BPM</span>
    <span class="fitcol" title="share of the song's onsets landing on the note grid">on-grid</span>
  </div>
  <div class="songs" id="songs"></div>
  <div class="hint">on-grid is how well the chart's tempo fits the music:
    85%+ is healthy, under 70% means the tempo is probably wrong.
    <b>map</b> marks a song with tempo changes.</div>

</div>

<div id="newpanel" hidden>
  <h2>New song</h2>
  <div class="grid">
    <div><label>YouTube URL or path to an audio file <span class="req">*</span></label>
         <input id="b_src" placeholder="https://youtu.be/... or /path/song.flac"></div>
    <div class="grid g2">
      <div><label>title <span class="req">*</span></label><input id="b_title"></div>
      <div><label>title translit</label><input id="b_tt"></div>
    </div>
    <div class="grid g2">
      <div><label>artist <span class="req">*</span></label><input id="b_artist"></div>
      <div><label>artist translit</label><input id="b_at"></div>
    </div>
    <div class="grid g2">
      <div><label>pack <span class="req">*</span></label>
           <input id="b_pack" list="packs"><datalist id="packs"></datalist></div>
      <div></div>
    </div>
    <div class="grid g2">
      <div><label>starts at</label><input id="b_starts_at" placeholder="0:25"></div>
      <div><label>cut at</label><input id="b_cut" placeholder="2:22"></div>
    </div>
    <div class="hint" style="margin:-2px 0 0">optional: nothing is charted
      before <b>starts at</b>, and the song ends at <b>cut at</b> with a fade.
      Both are times in the source audio, and both can be changed later.</div>
    <div class="row">
      <label style="margin:0"><input type="checkbox" id="b_novideo" style="width:auto">
        skip the background video (much faster)</label>
      <span style="flex:1"></span>
      <button class="primary" id="build">Build</button>
    </div>
  </div>
</div>
</section>

<section>
  <h2 id="dtitle">Nothing selected</h2>
  <div id="detail" class="muted">Pick a song on the left.</div>
</section>
</main>

<footer id="activity">
  <div class="bar"><i id="bar"></i></div>
  <div class="row" style="margin:6px 0 8px">
    <span class="muted" id="jobline">idle</span>
    <span style="flex:1"></span>
    <button id="togglelog">hide log</button>
    <button id="cancel" disabled>Cancel</button>
  </div>
  <pre id="log">Ready.</pre>
</footer>

<script>
const $ = s => document.querySelector(s);
let SONGS = [], SEL = null, JOB = null, CURSOR = 0, TIMER = null;

const api = async (path, opts) => {
  const r = await fetch(path, opts);
  const j = await r.json().catch(() => ({error: r.statusText}));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
};
const post = (path, body) => api(path, {
  method: 'POST', headers: {'Content-Type': 'application/json'},
  body: JSON.stringify(body)});

function esc(s){ return String(s ?? '').replace(/[&<>"]/g,
  c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }

// -- library ---------------------------------------------------------------
function fitPill(s){
  if (s.fit === null || s.fit === undefined) return '';
  const cls = s.fit < 0.70 ? 'bad' : s.fit < 0.85 ? 'warn' : '';
  return `<span class="pill ${cls}">${Math.round(s.fit*100)}%</span>`;
}
function renderSongs(){
  const q = $('#filter').value.trim().toLowerCase();
  // Match every name the song goes by, including the folder it lives in --
  // typing "Phantom Siita" should find a song titled もーいーかい？.
  const hay = s => [s.name, s.artist, s.tt, s.at, s.title]
    .filter(Boolean).join(' \u0000 ').toLowerCase();
  const list = SONGS.filter(s => !q || hay(s).includes(q));
  $('#count').textContent = `${list.length} of ${SONGS.length}`;
  $('#songs').innerHTML = list.map(s => `
    <div class="song ${SEL && SEL.pack===s.pack && SEL.title===s.title ? 'sel':''}"
         data-pack="${esc(s.pack)}" data-title="${esc(s.title)}">
      <span class="nm" title="${esc([s.name, s.tt, s.artist, s.at].filter(Boolean).join(' · '))}"
        >${esc(s.name)}${s.tt ? `<span class="tl"> ${esc(s.tt)}</span>` : ''
        }<span class="muted"> — ${esc(s.artist)}</span>${
          s.at ? `<span class="tl"> ${esc(s.at)}</span>` : ''}</span>
      ${s.tempo_map ? '<span class="pill">map</span>' : ''}
      <span class="bpm">${s.bpm ?? '?'}</span>
      <span class="fitcol">${fitPill(s)}</span>
    </div>`).join('') || '<div class="muted">No songs found.</div>';
  document.querySelectorAll('.song').forEach(el => el.onclick = () =>
    select(el.dataset.pack, el.dataset.title));
}

// -- detail ----------------------------------------------------------------
async function select(pack, title){
  SEL = {pack, title};
  renderSongs();
  $('#dtitle').textContent = title;
  $('#detail').innerHTML = '<span class="muted">reading…</span>';
  try {
    const d = await api(`/api/song?pack=${encodeURIComponent(pack)}&title=${encodeURIComponent(title)}`);
    renderDetail(d);
  } catch (e) { $('#detail').innerHTML = `<div class="err">${esc(e.message)}</div>`; }
}

// Two per row, in the order they are rendered: starts at and cut at are
// listed together because they are the two ends of the same decision.
const KNOBS = [
  ['bpm_hint','BPM hint','e.g. 170'],
  ['bpms','tempo map','0:00=150, 3:23=119, 3:25=150'],
  ['starts_at','starts at','0:25, or "clear"'],
  ['cut','cut at','2:22'],
  ['shift','shift (beats)','whole = barlines only (regenerates); 0.5 moves notes'],
  ['max_chain','max chain','longest run of 8ths; 3 is sparse, -1 clears'],
  ['density','density','0.85 = lighter, 0 clears'],
  ['grid_scale','grid scale','2 = quarters instead of 8ths'],
];

// 142.4 -> "2:22". Times in this UI are all on the source timeline.
function mmss(s){
  if (s === null || s === undefined) return '';
  const m = Math.floor(s / 60), r = Math.round(s - m * 60);
  return r === 60 ? `${m + 1}:00` : `${m}:${String(r).padStart(2,'0')}`;
}

function renderDetail(d){
  const s = d.summary;
  const sp = d.span || {};
  const marks = Object.entries(s.markers || {})
    .map(([k,v]) => `${k.replace('stepgen-','')}: ${esc(v)}`).join('  ·  ');
  $('#dtitle').textContent = s.name;
  $('#detail').innerHTML = `
    <div class="muted" style="margin-bottom:8px">
      ${esc(s.artist)} · ${s.bpm ?? '?'} BPM${s.tempo_map ? ' (map)' : ''} · offset ${esc(s.offset)}
      ${sp.chart_end != null ? ` · chart ends ${mmss(sp.chart_end)}` : ''}
      ${sp.audio_end != null ? ` · audio ends ${mmss(sp.audio_end)}` : ''}
    </div>
    ${marks ? `<div class="muted" style="margin-bottom:10px">${marks}</div>` : ''}
    <div class="scroll"><table>
      <tr><th>chart</th><th class="num">meter</th><th class="num">notes</th>
          <th class="num">nps</th><th class="num">peak</th><th class="num">jack</th>
          <th class="num">bal</th><th>flags</th></tr>
      ${d.charts.map(c => `<tr>
        <td>${esc(c.diff)}</td><td class="num">${c.meter}</td>
        <td class="num">${c.notes}</td><td class="num">${c.nps}</td>
        <td class="num">${c.peak_nps}</td><td class="num">${c.jack_pct}%</td>
        <td class="num">${c.balance}</td>
        <td class="${c.flags.length?'err':''}">${esc(c.flags.join('; '))}</td></tr>`).join('')}
    </table></div>
    <details><summary>Title, artist and transliterations</summary>
      <div class="grid g2" style="margin-top:8px">
        <div><label>title</label><input id="m_TITLE"></div>
        <div><label>artist</label><input id="m_ARTIST"></div>
        <div><label>title translit</label><input id="m_TITLETRANSLIT"></div>
        <div><label>artist translit</label><input id="m_ARTISTTRANSLIT"></div>
      </div>
      <div class="hint">Transliterations are what the game shows when it cannot
        render the original script. The folder on disk keeps its current name —
        nothing reads it back, so renaming it would only strand the cache.</div>
      <div class="row" style="margin-top:10px">
        <button id="savemeta">Save metadata</button>
        <span class="muted" id="metamsg"></span>
      </div>
    </details>

    <details open><summary>Rechart with different settings</summary>
      <div class="grid g2" style="margin-top:8px">
        ${KNOBS.map(([k,label,hint]) => `<div>
           <label>${label}</label><input id="k_${k}" placeholder="${esc(hint)}">
         </div>`).join('')}
      </div>
      <div class="hint">Blank leaves the stored value alone — use the clearing
        value shown in each box to remove one. Settings are saved in the song,
        so later rebuilds keep them.</div>
      ${sp.audio_end != null ? `<div class="hint"><b>cut at</b> shortens the
        audio and the video too, so the song actually ends there. To undo one,
        put <b>${mmss(sp.audio_end)}</b> — where the audio ends — in the box:
        the full media is kept aside on the first cut and restored from there.
        Audio the original build trimmed away is not in that copy, and only a
        rebuild from the source brings it back.</div>` : ''}
      <div class="row" style="margin-top:10px">
        <button class="primary" id="rechart">Rechart</button>
        <button id="check">Check timing</button>
        <span class="muted">timing check reads the audio, so it takes a moment</span>
      </div>
    </details>`;
  // The metadata form is populated from the file rather than left blank:
  // these are edits to existing values, not new ones.
  const meta = d.meta || {};
  ['TITLE','ARTIST','TITLETRANSLIT','ARTISTTRANSLIT'].forEach(
    k => { $('#m_'+k).value = meta[k] || ''; });
  $('#savemeta').onclick = saveMeta;
  $('#rechart').onclick = doRechart;
  $('#check').onclick = () => start('/api/check', {pack: s.pack, title: s.title});
}

async function saveMeta(){
  const body = {pack: SEL.pack, title: SEL.title};
  ['TITLE','ARTIST','TITLETRANSLIT','ARTISTTRANSLIT'].forEach(
    k => body[k] = $('#m_'+k).value.trim());
  $('#metamsg').textContent = 'saving…';
  try {
    await post('/api/metadata', body);
    $('#metamsg').textContent = 'saved — restart ITGMania to see it';
    await load();
    await select(SEL.pack, SEL.title);
  } catch (e) { $('#metamsg').innerHTML = `<span class="err">${esc(e.message)}</span>`; }
}

function doRechart(){
  const body = {pack: SEL.pack, title: SEL.title};
  KNOBS.forEach(([k]) => { const v = $('#k_'+k).value.trim(); if (v) body[k] = v; });
  start('/api/rechart', body);
}

// -- jobs ------------------------------------------------------------------
async function start(path, body){
  if (JOB && JOB.status === 'running') {
    $('#jobline').textContent = `still running: ${JOB.label} — cancel it first`;
    return;
  }
  setLog(false);          // a job is starting; its output is the point
  $('#log').textContent = '';
  CURSOR = 0;
  try { JOB = await post(path, body); }
  catch (e) { $('#log').textContent = 'error: ' + e.message; return; }
  $('#cancel').disabled = false;
  $('#jobline').textContent = JOB.label;
  poll();
}

async function poll(){
  clearTimeout(TIMER);
  let st;
  try { st = await api(`/api/job?id=${JOB.id}&since=${CURSOR}`); }
  catch (e) {
    // Same trap on the way out: leaving it 'running' would wedge the guard
    // just as surely as never updating it at all.
    JOB.status = 'error';
    $('#cancel').disabled = true;
    $('#jobline').textContent = 'lost the job: ' + e.message;
    return;
  }
  CURSOR = st.cursor;
  // Keep the local copy in step with the server. Without this JOB.status
  // stays 'running' for the life of the page and the guard in start()
  // refuses every job after the first.
  JOB.status = st.status;
  const lines = st.events.filter(e => e.type === 'log').map(e => e.message);
  if (lines.length) $('#log').textContent += lines.join('\n') + '\n';
  $('#log').scrollTop = $('#log').scrollHeight;
  const last = [...st.events].reverse().find(e => e.type === 'progress');
  $('#bar').style.width = Math.round((st.fraction || 0) * 100) + '%';
  if (last && last.stage) $('#jobline').textContent =
    `${st.label} — ${last.stage}${last.detail ? ' · ' + last.detail : ''}`;
  if (st.status === 'running') { TIMER = setTimeout(poll, 500); return; }
  $('#cancel').disabled = true;
  $('#jobline').textContent = `${st.label} — ${st.status}` +
    (st.error ? ': ' + st.error : '');
  if (st.status === 'done') {
    $('#bar').style.width = '100%';
    await load();
    if (SEL) select(SEL.pack, SEL.title);
  }
}

// One panel at a time on the left. Opening either closes the other: having
// the library and the build form stacked was the clutter, and a toggle that
// let both sit open again would not fix it. Closing both hands the full width
// to the selected song.
let VIEW = 'lib';
function setView(v){
  VIEW = v;
  $('#librarypanel').hidden = v !== 'lib';
  $('#newpanel').hidden = v !== 'new';
  $('#tab_lib').classList.toggle('on', v === 'lib');
  $('#tab_new').classList.toggle('on', v === 'new');
  document.querySelector('main').classList.toggle('wide', v === null);
  if (v === 'lib') $('#filter').focus();
}
$('#tab_lib').onclick = () => setView(VIEW === 'lib' ? null : 'lib');
$('#tab_new').onclick = () => setView(VIEW === 'new' ? null : 'new');

function setLog(hidden){
  $('#activity').classList.toggle('collapsed', hidden);
  $('#togglelog').textContent = hidden ? 'show log' : 'hide log';
  try { localStorage.setItem('stepgen.loghidden', hidden ? '1' : ''); } catch (e) {}
}
$('#togglelog').onclick = () =>
  setLog(!$('#activity').classList.contains('collapsed'));
try { setLog(localStorage.getItem('stepgen.loghidden') === '1'); } catch (e) {}

$('#cancel').onclick = () => JOB && post('/api/cancel', {id: JOB.id});
$('#build').onclick = () => start('/api/build', {
  source: $('#b_src').value.trim(), title: $('#b_title').value.trim(),
  artist: $('#b_artist').value.trim(), pack: $('#b_pack').value.trim(),
  titletranslit: $('#b_tt').value.trim(),
  artisttranslit: $('#b_at').value.trim(),
  // Same names the rechart knobs use, so rechart_args() parses them.
  starts_at: $('#b_starts_at').value.trim(), cut: $('#b_cut').value.trim(),
  novideo: $('#b_novideo').checked});

// -- boot ------------------------------------------------------------------
async function load(){
  const cfg = await api('/api/config');
  $('#where').textContent = cfg.paths.find(p => p.label === 'songs')?.value || '';
  $('#packs').innerHTML = cfg.packs.map(p => `<option value="${esc(p)}">`).join('');
  if (!$('#b_pack').value && cfg.packs.length) $('#b_pack').value = cfg.packs[0];
  SONGS = await api('/api/songs');
  renderSongs();
}
$('#filter').oninput = renderSongs;
$('#reload').onclick = load;
load().catch(e => $('#log').textContent = 'could not reach the server: ' + e.message);
</script></body></html>
"""


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    serve(a.host, a.port, open_browser=not a.no_browser)
