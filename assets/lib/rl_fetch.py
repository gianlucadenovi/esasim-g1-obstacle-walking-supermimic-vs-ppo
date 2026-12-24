"""Robot Lab · robots on the web: a GitHub folder (every file under it), a GitHub file, or any URL of a file or zip."""
import json
import os
import re
def is_web(source):
    s = str(source or "")
    return s.startswith("http") and ("github.com/" in s or s.lower().split("?")[0].endswith((".zip", ".xml", ".urdf", ".stl", ".obj")))


def fetch(source, work, log, max_files=600, max_mb=300):
    """the files of a robot on the web into work/: a GitHub folder (https://github.com/<owner>/<repo>/tree/<ref>/<path>,
    every file under it), a GitHub file (blob URL), or any URL of a file or zip. Returns the local paths."""
    import urllib.parse
    import urllib.request
    os.makedirs(work, exist_ok=True)
    hdr = {"User-Agent": "EsaSim Robot Lab"}

    def get(url, timeout=120):
        with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=timeout) as r:
            return r.read()
    out, total = [], 0
    m = re.match(r"https://github\.com/([^/]+)/([^/]+)/(tree|blob)/([^/]+)/?(.*)$", source.strip())
    if m:
        owner, repo, kind, ref, path = m.groups()
        path = urllib.parse.unquote(path).strip("/")
        if kind == "blob":
            items = [(path, "https://raw.githubusercontent.com/%s/%s/%s/%s" % (owner, repo, ref, urllib.parse.quote(path)))]
        else:
            items, todo = [], [path]
            while todo:
                p = todo.pop()
                lst = json.loads(get("https://api.github.com/repos/%s/%s/contents/%s?ref=%s" % (owner, repo, urllib.parse.quote(p), ref), 60))
                for it in lst if isinstance(lst, list) else [lst]:
                    if it.get("type") == "dir":
                        todo.append(it["path"])
                    elif it.get("type") == "file" and it.get("download_url"):
                        items.append((it["path"], it["download_url"]))
                if len(items) > max_files:
                    raise ValueError("%s has more than %d files: name the robot's own folder." % (source, max_files))
        base = path if kind == "tree" else os.path.dirname(path)
        log("Fetching %d files from GitHub (%s/%s, %s)." % (len(items), owner, repo, path or "/"))
        for rel, url in items:
            if rel.lower().endswith((".gif", ".md", ".ipynb", ".py", ".txt", ".cff", ".toml", ".mp4", ".webm")):
                continue                    # (pictures are kept: a model's textures are pictures too)
            data = get(url)
            total += len(data)
            if total > max_mb * 1e6:
                raise ValueError("%s is larger than %d MB." % (source, max_mb))
            dst = os.path.join(work, os.path.relpath(rel, base) if base else rel)
            os.makedirs(os.path.dirname(dst) or work, exist_ok=True)
            with open(dst, "wb") as fh:
                fh.write(data)
            out.append(dst)
    else:
        name = os.path.basename(urllib.parse.urlparse(source).path) or "robot.zip"
        dst = os.path.join(work, name)
        data = get(source)
        total = len(data)
        with open(dst, "wb") as fh:
            fh.write(data)
        out.append(dst)
    log("Fetched %d files (%.1f MB)." % (len(out), total / 1e6))
    return out
