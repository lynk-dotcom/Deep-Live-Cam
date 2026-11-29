"""
Deep-Live-Cam x Lynkio — room-based WebSocket server.
Each host owns a room. Viewers must be accepted by the host before
receiving frames. Only the host's frames are deepfaked.
Memory-optimized for 2GB RAM.
"""
import os, sys, types, base64, re, json, asyncio, time, uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("INSIGHTFACE_HOME", str(ROOT / "models" / "insightface"))
os.environ.setdefault("HOME", str(ROOT / "models"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "faces").mkdir(exist_ok=True)

def _install_ui_stub():
    stub = types.ModuleType("modules.ui")
    def _noop(*_a, **_k): return None
    for n in ("update_status","init","destroy","close","create_analyser",
              "register_analyser","register_frame_processor","set_frame_processor",
              "start","start_preview","stop_preview","init_preview",
              "update_preview","update_tk_image","update_frame"):
        setattr(stub, n, _noop)
    stub.__dict__["__getattr__"] = lambda _n: _noop
    stub.UI_AVAILABLE = False
    sys.modules["modules.ui"] = stub
_install_ui_stub()

sys.path.insert(0, str(ROOT))
os.environ["PATH"] = str(ROOT) + os.pathsep + os.environ.get("PATH", "")

import cv2, numpy as np
import insightface
_orig_init = insightface.app.FaceAnalysis.__init__
def _patched_init(self, *args, **kwargs):
    _orig_init(self, *args, **kwargs)
    self.prepare(ctx_id=-1, det_size=(320, 320))
insightface.app.FaceAnalysis.__init__ = _patched_init

from download import download_models
download_models()

import modules.globals
_p = os.environ.get("EXECUTION_PROVIDER", "cpu").lower()
modules.globals.execution_providers = {
    "cuda":   ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "coreml": ["CoreMLExecutionProvider", "CPUExecutionProvider"],
}.get(_p, ["CPUExecutionProvider"])

from modules.face_analyser import get_one_face
from modules.processors.frame.core import get_frame_processors_modules

try:
    _processors = get_frame_processors_modules(["face_swapper"])
    print(f"[DLC] preflight OK — {len(_processors)} processor(s)", flush=True)
except BaseException as e:
    import traceback; traceback.print_exc()
    print(f"[DLC] FATAL: {e!r}", flush=True)
    sys.exit(1)

TARGET_FPS   = float(os.environ.get("TARGET_FPS", "5"))
MAX_W        = int(os.environ.get("MAX_WIDTH",  "384"))
MAX_H        = int(os.environ.get("MAX_HEIGHT", "288"))
JPEG_QUALITY = int(os.environ.get("JPEG_QUALITY", "70"))

# ------------------------------------------------------------------
# State
# ------------------------------------------------------------------
_lock     = asyncio.Lock()          # serializes heavy frame processing
_clients  = {}                      # client_id -> client object
_rooms    = {}                      # room_id -> {
                                    #   "name": str,
                                    #   "host_id": client_id,
                                    #   "viewers": set(client_id),
                                    #   "pending": dict(client_id -> True),
                                    #   "face":    insightface face or None,
                                    #   "face_name": str or None,
                                    #   "streaming": bool,
                                    # }
_client_room = {}                   # client_id -> room_id (host OR viewer)


def _new_room_id():
    while True:
        rid = uuid.uuid4().hex[:8]
        if rid not in _rooms:
            return rid


def _resize(frame):
    h, w = frame.shape[:2]
    if w <= MAX_W and h <= MAX_H: return frame
    s = min(MAX_W / w, MAX_H / h)
    return cv2.resize(frame, (int(w*s), int(h*s)), interpolation=cv2.INTER_AREA)

def _encode_jpeg(bgr):
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return buf.tobytes() if ok else None

def _decode_jpeg(data: bytes):
    arr = np.frombuffer(data, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

def _safe_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9 _-]", "", name or "").strip()[:32] or "unnamed"

def _list_faces():
    return sorted([p.stem for p in (ROOT / "faces").glob("*.jpg")])

def _process_frame_sync(bgr, face):
    for p in _processors:
        bgr = p.process_frame(face, bgr)
    return bgr

def _load_face_into_room(room, name: str):
    path = ROOT / "faces" / f"{name}.jpg"
    if not path.exists(): return False
    bgr = cv2.imread(str(path))
    if bgr is None: return False
    h, w = bgr.shape[:2]
    if w > 720:
        s = 720 / w
        bgr = cv2.resize(bgr, (720, int(h * s)), interpolation=cv2.INTER_AREA)
    face = get_one_face(bgr)
    if face is None: return False
    room["face"] = face
    room["face_name"] = name
    # Keep globals consistent (some DLC versions rely on them for the swap step)
    modules.globals.source_path = str(path)
    modules.globals.frame_processors = ["face_swapper"]
    print(f"[DLC] room {room['id']}: loaded face '{name}'", flush=True)
    return True


def _public_rooms():
    return [
        {
            "id": rid,
            "name": r["name"],
            "viewer_count": len(r["viewers"]),
            "streaming": bool(r["streaming"]),
            "face": r["face_name"],
        }
        for rid, r in _rooms.items()
    ]


async def _send_json(client_id, event, data):
    c = _clients.get(client_id)
    if c is None: return
    try:
        await c.send(json.dumps({"event": event, "data": data}))
    except Exception:
        pass


async def _broadcast_json(client_ids, event, data, exclude=None):
    for cid in list(client_ids):
        if cid == exclude: continue
        await _send_json(cid, event, data)


async def _send_out(client_ids, payload, exclude=None):
    for cid in list(client_ids):
        if cid == exclude: continue
        c = _clients.get(cid)
        if c is None: continue
        try:
            await c.send_binary_event("out", payload)
        except Exception:
            pass


def _cleanup_stale_rooms():
    dead = [rid for rid, r in _rooms.items() if r["host_id"] not in _clients]
    for rid in dead:
        print(f"[DLC] cleaning stale room {rid}", flush=True)
        del _rooms[rid]


# ------------------------------------------------------------------
# App
# ------------------------------------------------------------------
from lynkio import Lynk, render_template

app = Lynk(
    host="0.0.0.0",
    port=int(os.environ.get("PORT", "8080")),
    protocol="AUTO",
    serve_client=True,
    rate_limit=120,
    max_payload_size=20 * 1024 * 1024,
    debug=False,
)

app.static("/faces", str(ROOT / "faces"))

@app.get("/")
async def index(req):
    return render_template("index.html", {"title": "Deep-Live-Cam Studio"})


@app.on_internal("connect")
async def on_connect(client, _):
    _clients[client.id] = client
    _cleanup_stale_rooms()
    print(f"[DLC] connected: {client.id}", flush=True)
    await client.send(json.dumps({
        "event": "ready",
        "data": {
            "client_id": client.id,
            "rooms": _public_rooms(),
            "faces": _list_faces(),
        },
    }))


@app.on_internal("disconnect")
async def on_disconnect(client, _):
    cid = client.id
    _clients.pop(cid, None)
    rid = _client_room.pop(cid, None)
    if not rid:
        print(f"[DLC] disconnected (idle): {cid}", flush=True)
        return

    room = _rooms.get(rid)
    if not room:
        return

    if room["host_id"] == cid:
        # Host left — tear the room down.
        viewers = list(room["viewers"])
        del _rooms[rid]
        for vid in viewers:
            _client_room.pop(vid, None)
            await _send_json(vid, "room_closed", {"reason": "host_disconnected"})
        print(f"[DLC] host left, room {rid} closed", flush=True)
    else:
        # Viewer left.
        was_pending = cid in room["pending"]
        room["viewers"].discard(cid)
        room["pending"].pop(cid, None)
        if not was_pending:
            await _send_json(room["host_id"], "viewer_left", {"viewer_id": cid})
        else:
            await _send_json(room["host_id"], "pending_removed", {"viewer_id": cid})
        print(f"[DLC] viewer left room {rid}: {cid}", flush=True)


# ------------------------------------------------------------------
# Room listing / creation
# ------------------------------------------------------------------
@app.on("list_rooms")
async def ws_list_rooms(client, _):
    _cleanup_stale_rooms()
    await client.send(json.dumps({
        "event": "rooms_list",
        "data": {"rooms": _public_rooms()},
    }))


@app.on("create_room")
async def ws_create_room(client, data):
    if client.id in _client_room:
        await client.send(json.dumps({
            "event": "error", "data": "You are already in a room."}))
        return
    name = (data.get("name") or "").strip()[:48] or "Untitled Room"
    rid = _new_room_id()
    _rooms[rid] = {
        "id": rid,
        "name": name,
        "host_id": client.id,
        "viewers": set(),
        "pending": {},
        "face": None,
        "face_name": None,
        "streaming": False,
    }
    _client_room[client.id] = rid
    print(f"[DLC] room created: {rid} '{name}' by {client.id}", flush=True)
    await client.send(json.dumps({
        "event": "room_created",
        "data": {"id": rid, "name": name},
    }))


@app.on("close_room")
async def ws_close_room(client, _):
    rid = _client_room.get(client.id)
    if not rid: return
    room = _rooms.get(rid)
    if not room or room["host_id"] != client.id: return
    viewers = list(room["viewers"])
    del _rooms[rid]
    _client_room.pop(client.id, None)
    for vid in viewers:
        _client_room.pop(vid, None)
        await _send_json(vid, "room_closed", {"reason": "host_closed"})
    await client.send(json.dumps({"event": "room_left", "data": {}}))
    print(f"[DLC] room {rid} closed by host", flush=True)


# ------------------------------------------------------------------
# Join approval flow
# ------------------------------------------------------------------
@app.on("request_join")
async def ws_request_join(client, data):
    rid = data.get("room_id")
    room = _rooms.get(rid)
    if not room:
        await client.send(json.dumps({
            "event": "error", "data": "Room not found."}))
        return
    if client.id == room["host_id"]:
        await client.send(json.dumps({
            "event": "error", "data": "You are the host of this room."}))
        return
    if client.id in _client_room:
        await client.send(json.dumps({
            "event": "error", "data": "You are already in a room."}))
        return

    room["pending"][client.id] = True
    _client_room[client.id] = rid
    print(f"[DLC] join request: {client.id} -> room {rid}", flush=True)
    await client.send(json.dumps({
        "event": "join_pending",
        "data": {"room_id": rid, "room_name": room["name"]},
    }))
    await _send_json(room["host_id"], "join_request", {
        "viewer_id": client.id,
        "room_id": rid,
    })


@app.on("accept_join")
async def ws_accept_join(client, data):
    rid = _client_room.get(client.id)
    room = _rooms.get(rid) if rid else None
    if not room or room["host_id"] != client.id: return

    vid = data.get("viewer_id")
    if vid not in room["pending"]: return
    if vid not in _clients:
        # Viewer disconnected while pending.
        room["pending"].pop(vid, None)
        return

    room["pending"].pop(vid, None)
    room["viewers"].add(vid)
    print(f"[DLC] join accepted: {vid} -> room {rid}", flush=True)

    await _send_json(vid, "join_accepted", {
        "room_id": rid,
        "room_name": room["name"],
        "host_id": room["host_id"],
        "streaming": bool(room["streaming"]),
        "face": room["face_name"],
    })
    await _send_json(client.id, "viewer_joined", {"viewer_id": vid})


@app.on("reject_join")
async def ws_reject_join(client, data):
    rid = _client_room.get(client.id)
    room = _rooms.get(rid) if rid else None
    if not room or room["host_id"] != client.id: return
    vid = data.get("viewer_id")
    room["pending"].pop(vid, None)
    _client_room.pop(vid, None)
    print(f"[DLC] join rejected: {vid} -> room {rid}", flush=True)
    await _send_json(vid, "join_rejected", {})


@app.on("leave_room")
async def ws_leave_room(client, _):
    rid = _client_room.get(client.id)
    if not rid: return
    room = _rooms.get(rid)
    if not room: 
        _client_room.pop(client.id, None)
        return
    if room["host_id"] == client.id:
        # Delegate to close_room
        await ws_close_room(client, {})
        return
    room["viewers"].discard(client.id)
    room["pending"].pop(client.id, None)
    _client_room.pop(client.id, None)
    await _send_json(room["host_id"], "viewer_left", {"viewer_id": client.id})
    await client.send(json.dumps({"event": "room_left", "data": {}}))


# ------------------------------------------------------------------
# Streaming status
# ------------------------------------------------------------------
@app.on("start_streaming")
async def ws_start_streaming(client, _):
    rid = _client_room.get(client.id)
    room = _rooms.get(rid) if rid else None
    if not room or room["host_id"] != client.id: return
    room["streaming"] = True
    await _broadcast_json(room["viewers"], "host_streaming", {"online": True})

@app.on("stop_streaming")
async def ws_stop_streaming(client, _):
    rid = _client_room.get(client.id)
    room = _rooms.get(rid) if rid else None
    if not room or room["host_id"] != client.id: return
    room["streaming"] = False
    await _broadcast_json(room["viewers"], "host_streaming", {"online": False})


# ------------------------------------------------------------------
# Face management (host-only, per-room)
# ------------------------------------------------------------------
@app.on("save_face")
async def ws_save_face(client, data):
    name = _safe_name(data.get("name", ""))
    b64  = data.get("image", "")
    if not name or not b64: return
    try:
        raw = base64.b64decode(b64.split(",")[-1])
        bgr = _decode_jpeg(raw)
        if bgr is None: return
        cv2.imwrite(str(ROOT / "faces" / f"{name}.jpg"), bgr)
        # Try to auto-select it for the host's room, if they have one.
        rid = _client_room.get(client.id)
        room = _rooms.get(rid) if rid else None
        if room and room["host_id"] == client.id and _load_face_into_room(room, name):
            await client.send(json.dumps({
                "event": "face_saved",
                "data": {"name": name, "faces": _list_faces()},
            }))
            await client.send(json.dumps({
                "event": "face_changed", "data": {"name": name},
            }))
        else:
            await client.send(json.dumps({
                "event": "face_saved",
                "data": {"name": name, "faces": _list_faces()},
            }))
    except Exception as e:
        await client.send(json.dumps({"event": "error", "data": str(e)}))


@app.on("select_face")
async def ws_select_face(client, data):
    rid = _client_room.get(client.id)
    room = _rooms.get(rid) if rid else None
    if not room or room["host_id"] != client.id:
        await client.send(json.dumps({
            "event": "error", "data": "Only hosts can select a face."}))
        return
    name = data.get("name", "")
    if _load_face_into_room(room, name):
        await client.send(json.dumps({
            "event": "face_changed", "data": {"name": name}}))
    else:
        await client.send(json.dumps({
            "event": "error", "data": "No face detected."}))


@app.on("delete_face")
async def ws_delete_face(client, data):
    name = _safe_name(data.get("name", ""))
    path = ROOT / "faces" / f"{name}.jpg"
    if path.exists():
        path.unlink()
        # Clear from any room using it
        for r in _rooms.values():
            if r["face_name"] == name:
                r["face"] = None
                r["face_name"] = None
    await client.send(json.dumps({
        "event": "face_deleted",
        "data": {"faces": _list_faces()},
    }))


# ------------------------------------------------------------------
# Frame routing
# ------------------------------------------------------------------
@app.on_binary_event("frame")
async def ws_frame(client, payload: bytes):
    cid = client.id
    rid = _client_room.get(cid)
    room = _rooms.get(rid) if rid else None
    if not room:
        return

    # ---- HOST FRAME: deepfake + broadcast to host + viewers ----
    if room["host_id"] == cid:
        if _lock.locked():
            return
        async with _lock:
            try:
                bgr = _decode_jpeg(payload)
                if bgr is None:
                    await _send_out([cid] + list(room["viewers"]), payload)
                    return
                bgr = _resize(bgr)
                if room["face"] is not None:
                    out_bgr = await asyncio.to_thread(
                        _process_frame_sync, bgr, room["face"])
                else:
                    out_bgr = bgr
                out = _encode_jpeg(out_bgr) or payload
                await _send_out([cid] + list(room["viewers"]), out)
            except BaseException as e:
                print(f"[DLC] host frame error: {e!r}", flush=True)
                try:
                    await _send_out([cid] + list(room["viewers"]), payload)
                except Exception:
                    pass
        return

    # ---- VIEWER FRAME: raw forward to host only ----
    if cid in room["viewers"]:
        host_id = room["host_id"]
        # Prefix with viewer_id so the host can route to the right tile.
        framed = cid.encode("ascii") + b"\x00" + payload
        hc = _clients.get(host_id)
        if hc is None: return
        try:
            await hc.send_binary_event("viewer_frame", framed)
        except Exception:
            pass


if __name__ == "__main__":
    print("Server running on 8080")
    app.run()