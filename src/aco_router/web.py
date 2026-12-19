"""Local-only HTTP interface; CPU searches run in a separate process."""
import configparser
from contextlib import asynccontextmanager
import json
import multiprocessing
from pathlib import Path
import threading
import time
import traceback
import uuid
from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from .settings import Settings, PROFILES
import base64
from .geodata import (atomic_json, availability, datasets_at, discover_local, discover_lidar, grid_estimate, remember_tiles,
                      search_bounds, load_layers, resolve_auto, terrain_images, verify_coverage)
from .calibration import KINDS, calibrate, variants
from .planner import find_routes, geojson, gpx


LOG_LIMIT = 5_000_000
# Job kinds besides searches and calibrations.
VERIFY = "verify_coverage"
# The least-effort journey (least_effort.service, completion plan C1): runs in one persistent worker process that
# keeps the last search, so a job changing only the origin starts from it.
LEAST_EFFORT = "least_effort"
# Phase-log entries and stage routes kept per job for the live view.
MAX_PHASES = 200
MAX_STAGES = 200


def diagnostic(log_file, **record):
    """Append one JSON line to the local diagnostics log; never raises."""
    try:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True,exist_ok=True)
        if log_file.exists() and log_file.stat().st_size > LOG_LIMIT:
            log_file.replace(log_file.with_suffix(".jsonl.1"))
        line = json.dumps({"time":time.strftime("%Y-%m-%dT%H:%M:%S%z")} | record,default=str)
        with open(log_file,"a") as handle: handle.write(line+"\n")
    except Exception:
        pass


def run_job(directory, payload, kind, log_file=None, memo=None):
    directory = Path(directory)
    started = time.time()
    def log(**record):
        if log_file: diagnostic(log_file,source="job",job=directory.name,kind=kind,elapsed_s=round(time.time()-started,1),**record)
    status_file = directory/"status.json"
    def cancelled(): return (directory/"cancel").exists()
    # The live view outlives individual progress messages: the latest snapshot, a phase log and
    # every stage route are kept and written with each status update.
    view = {"live":None,"phases":[],"stages":[]}
    latest = {}
    def progress(info):
        info = dict(info)
        if "live" in info:
            view["live"] = info.pop("live")
        if "stage" in info:
            # Stage routes change rarely: they live in their own file, written only when one arrives.
            view["stages"] = (view["stages"]+[info.pop("stage")])[-MAX_STAGES:]
            atomic_json(directory/"stages.json",view["stages"])
        phase = info.get("phase")
        if phase and (not view["phases"] or view["phases"][-1]["phase"]!=phase):
            view["phases"] = (view["phases"]+[{"phase":phase,"elapsed_s":round(time.time()-started,1)}])[-MAX_PHASES:]
        if info:
            latest.clear(); latest.update(info)
        atomic_json(status_file,{"state":"running","progress":dict(latest),"updated_at":time.time(),"kind":kind,
                                 "live":view["live"],"phases":view["phases"],"stage_count":len(view["stages"])})
    def publish(result):
        atomic_json(directory/"result.json",result)
        if 'settings' in result:
            atomic_json(directory/"settings.json",result['settings'])
    try:
        if kind==LEAST_EFFORT:
            from least_effort import service
            result = service.run(directory,payload,cancelled=cancelled,progress=progress,memo=memo)
            publish(result)
            atomic_json(status_file,{"state":"finished","outcome":result.get("status"),"kind":kind,"phases":view["phases"],"stage_count":0})
            log(event="finished",outcome=result.get("status"),warnings=result.get("warnings"),kept_reused=result.get("kept_reused"))
            return
        settings = Settings.from_dict(payload)
        if kind==VERIFY:
            result = verify_coverage(settings,cancelled=cancelled,progress=progress)
        elif kind.startswith("calibrate_"):
            result = calibrate(settings,kind.removeprefix("calibrate_"),cancelled=cancelled,progress=progress,publish=publish)
        else:
            result = find_routes(settings,cancelled=cancelled,progress=progress,publish=publish)
        publish(result)
        atomic_json(status_file,{"state":"finished","outcome":result.get("status"),"kind":kind,"phases":view["phases"],"stage_count":len(view["stages"])})
        log(event="finished",outcome=result.get("status"),warnings=result.get("warnings"),
            routes=[{key:route.get(key) for key in ("id","validated","validation_errors","cost","cost_terms","optimal","status","profile")}
                    | {"metrics":{k:v for k,v in route.get("metrics",{}).items() if not isinstance(v,(list,dict))}} for route in result.get("routes",[])])
    except InterruptedError:
        atomic_json(status_file,{"state":"finished","outcome":"cancelled","kind":kind})
        log(event="cancelled")
    except Exception as exc:
        atomic_json(status_file,{"state":"failed","error":str(exc),"kind":kind})
        log(event="failed",error=str(exc),traceback=traceback.format_exc())


def serve_least_effort(jobs, log_file=None):
    """The persistent least-effort worker: runs (directory, payload) jobs from the queue in turn, keeping the last
    search between them (run_job's memo); None stops it."""
    import queue
    memo = {}
    while True:
        try:
            job = jobs.get(timeout=5)
        except queue.Empty:  # a server killed without stopping it leaves the worker nothing to serve
            if not multiprocessing.parent_process().is_alive():
                return
            continue
        if job is None:
            return
        run_job(*job, LEAST_EFFORT, log_file, memo)


def create_app(defaults=None):
    defaults = defaults or Settings()
    root = Path(defaults.work_dir).resolve()/"jobs"
    root.mkdir(parents=True,exist_ok=True)
    log_file = Path(defaults.work_dir).resolve()/"logs"/"diagnostics.jsonl"
    processes = {}
    worker = {}  # the persistent least-effort worker: process and job queue
    lock = threading.Lock()
    @asynccontextmanager
    async def lifespan(app):
        yield
        for job_id,process in processes.items():
            if running(job_id,process): (root/job_id/"cancel").touch()
        if worker:
            worker["queue"].put(None)
        for process in {id(p):p for p in processes.values()}.values():  # the worker once, though it ran many jobs
            if process.is_alive():
                process.join(timeout=2)
                if process.is_alive(): process.terminate(); process.join(timeout=2)
    app = FastAPI(title="Trail Planner",lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=["localhost","127.0.0.1","[::1]","testserver"])

    @app.middleware("http")
    async def same_origin(request:Request,call_next):
        origin = request.headers.get("origin")
        if origin and origin != str(request.base_url).rstrip("/"):
            return Response("Cross-origin access is disabled",status_code=403)
        return await call_next(request)

    @app.middleware("http")
    async def log_requests(request:Request,call_next):
        started = time.perf_counter()
        response = await call_next(request)
        path = request.url.path
        quiet = path=="/api/log" or (request.method=="GET" and (not path.startswith("/api/") or path.startswith("/api/jobs/")))
        if response.status_code>=400 or not quiet:
            diagnostic(log_file,source="server",event="request",method=request.method,path=path,
                       status=response.status_code,ms=round((time.perf_counter()-started)*1000))
        return response

    @app.exception_handler(HTTPException)
    async def log_http_error(request:Request,exc:HTTPException):
        diagnostic(log_file,source="server",event="http_error",path=request.url.path,status=exc.status_code,detail=exc.detail)
        return await http_exception_handler(request,exc)

    @app.exception_handler(Exception)
    async def log_crash(request:Request,exc:Exception):
        diagnostic(log_file,source="server",event="exception",path=request.url.path,error=repr(exc),traceback=traceback.format_exc())
        return JSONResponse({"detail":f"Internal error: {exc}"},status_code=500)

    @app.post("/api/log",status_code=204)
    def client_log(payload:dict):
        for record in payload.get("events",[])[:100]:
            if isinstance(record,dict) and len(json.dumps(record,default=str))<20_000:
                diagnostic(log_file,**record,source="client")
        return Response(status_code=204)

    def settings_for(payload):
        try:
            # Resolve through the same strict model as the CLI; do not ignore fields.
            return Settings.from_dict(payload)
        except (ValueError,TypeError,AttributeError) as exc:
            raise HTTPException(422,str(exc)) from exc

    def job_dir(job_id):
        try:
            if str(uuid.UUID(job_id))!=job_id: raise ValueError()
        except ValueError:
            raise HTTPException(404,"Unknown job")
        path = root/job_id
        if not path.is_dir(): raise HTTPException(404,"Unknown job")
        return path

    @app.get("/api/settings")
    def get_settings():
        from least_effort import service
        return {"defaults":defaults.to_dict(),"profiles":PROFILES,"profile_notice":"Provisional planning presets; not ability certifications.",
                "least_effort":service.describe()}

    @app.post("/api/coverage")
    def coverage(payload:dict):
        settings = settings_for(payload)
        sources,skipped = discover_local(settings)
        try:
            settings,auto = resolve_auto(settings,mrdem=False)
        except FileNotFoundError as exc:
            auto = {"dataset":None,"reason":str(exc)}
        layers = load_layers(settings,fetch=False)
        return {"bounds":list(search_bounds(settings)[2]),"auto":auto,"local_sources":sources,"skipped_sources":skipped,
                "layers":{name:value['status'] for name,value in layers.items()},"availability":availability(settings)}

    @app.post("/api/coverage/point")
    def coverage_point(payload:dict):
        settings = settings_for(payload.get("settings",{}))
        try:
            lon, lat = float(payload["lon"]), float(payload["lat"])
        except (KeyError,TypeError,ValueError) as exc:
            raise HTTPException(422,"lon and lat are required") from exc
        return {"lon":lon,"lat":lat,"datasets":datasets_at(settings,lon,lat)}

    @app.post("/api/area")
    def area(payload:dict):
        """Size, grid and memory estimate of a search area at the resolution it would use."""
        settings = settings_for(payload)
        try:
            resolved,auto = resolve_auto(settings,mrdem=False)
        except FileNotFoundError as exc:
            raise HTTPException(409,str(exc)) from exc
        crs,bounds,wgs = search_bounds(resolved)
        estimate = grid_estimate(resolved)
        width, height = bounds[2]-bounds[0], bounds[3]-bounds[1]
        area_km2 = width*height/1e6
        if settings.search_polygon:
            from pyproj import Geod
            area_km2 = abs(Geod(ellps="WGS84").polygon_area_perimeter(*zip(*settings.search_polygon))[0])/1e6
        return {"area_km2":area_km2,"box_km2":width*height/1e6,"resolution_m":resolved.resolution_m,"auto":auto,**estimate,"bounds":list(wgs)}

    @app.post("/api/terrain")
    def terrain(payload:dict):
        settings = settings_for(payload)
        try:
            images = terrain_images(settings)
        except FileNotFoundError as exc:
            raise HTTPException(409,str(exc)) from exc
        except MemoryError as exc:
            raise HTTPException(413,str(exc)) from exc
        for name in ("hillshade","slope"):
            images[name] = {"bounds":images[name]["bounds"],"url":"data:image/png;base64,"+base64.b64encode(images[name]["png"]).decode()}
        return images | {"note":"Derived from local elevation only; works without basemap tiles."}

    @app.post("/api/discover")
    def discover(payload:dict):
        settings = settings_for(payload)
        try:
            tiles = discover_lidar(search_bounds(settings)[2])
        except Exception as exc:
            raise HTTPException(502,str(exc)) from exc
        remember_tiles(settings,tiles)
        return {"tiles":tiles}

    def running(job_id,process):
        """A job still running: its process is alive and its status says so (the least-effort worker outlives its jobs)."""
        if not process.is_alive(): return False
        try:
            return json.loads((root/job_id/"status.json").read_text()).get("state")=="running"
        except OSError:  # a job directory removed: its own process still runs, the worker does not run it
            return process is not worker.get("process")
        except ValueError:
            return True

    def least_effort_job(payload):
        from least_effort import service
        ok,reason = service.available()
        if not ok: raise HTTPException(409,reason)
        job = {k:payload.get(k) for k in ("settings","least_effort","options") if payload.get(k) is not None}
        try:
            existing,_,_ = service.settings_of(job)
        except (ValueError,TypeError,AttributeError,configparser.Error) as exc:
            raise HTTPException(422,str(exc)) from exc
        return existing,job

    @app.post("/api/jobs",status_code=202)
    def create_job(payload:dict):
        kind = payload.get("kind","search")
        if kind not in ("search",VERIFY,LEAST_EFFORT,*(f"calibrate_{k}" for k in KINDS)): raise HTTPException(422,"Unknown job kind")
        if kind==LEAST_EFFORT:
            settings,job = least_effort_job(payload)
        else:
            settings = settings_for(payload.get("settings",{}))
        if kind.startswith("calibrate_"):
            try:
                variants(settings,kind.removeprefix("calibrate_"))
            except ValueError as exc:
                raise HTTPException(422,str(exc)) from exc
        diagnostic(log_file,source="server",event="job_settings",kind=kind,settings=settings.to_dict())
        with lock:
            if any(running(j,p) for j,p in processes.items()):
                raise HTTPException(409,"Another job is active. Cancel it or wait for completion.")
            job_id = str(uuid.uuid4())
            directory = root/job_id
            directory.mkdir()
            atomic_json(directory/"settings.json",settings.to_dict())
            atomic_json(directory/"status.json",{"state":"running","kind":kind,"progress":{"phase":"starting"}})
            if kind==LEAST_EFFORT:
                if not worker or not worker["process"].is_alive():
                    context = multiprocessing.get_context("spawn")
                    worker["queue"] = context.Queue()
                    worker["process"] = context.Process(target=serve_least_effort,args=(worker["queue"],str(log_file)),daemon=True)
                    worker["process"].start()
                worker["queue"].put((str(directory),job))
                process = worker["process"]
            else:
                process = multiprocessing.get_context("spawn").Process(target=run_job,args=(str(directory),settings.to_dict(),kind,str(log_file)))
                process.start()
            processes[job_id] = process
        diagnostic(log_file,source="server",event="job_started",job=job_id,kind=kind)
        return {"id":job_id}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id:str,stages_since:int=0):
        directory = job_dir(job_id)
        status = json.loads((directory/"status.json").read_text())
        # Stage routes accumulate; a client sends how many it already has.
        stages_file = directory/"stages.json"
        stages = json.loads(stages_file.read_text()) if stages_file.exists() else []
        status["stage_count"] = len(stages)
        status["stages"] = stages[max(stages_since,0):]
        process = processes.get(job_id)
        if status["state"]=="running" and (process is None or not process.is_alive()):
            status = json.loads((directory/"status.json").read_text())
            if status["state"]=="running":
                status = {"state":"failed","error":"Worker stopped or server restarted; any saved candidates are retained."}
        result_file = directory/"result.json"
        return status | {"id":job_id,"result":json.loads(result_file.read_text()) if result_file.exists() else None}

    @app.post("/api/least_effort/compare")
    def least_effort_compare(payload:dict):
        """C3: a least-effort job's journeys, a trail-alignment job's route and uploaded GPX, scored on the journey's grid
        by one evaluator (least_effort.compare)."""
        from least_effort import compare, service
        def finished(job_id):
            path = job_dir(str(job_id))/"result.json"
            if not path.exists(): raise HTTPException(409,"That job has no result yet")
            return json.loads(path.read_text())
        result = finished(payload.get("job",""))
        if result.get("kind")!=LEAST_EFFORT: raise HTTPException(409,"Compare needs a least-effort journey")
        trail = finished(payload["trail_job"]) if payload.get("trail_job") else None
        if trail is not None and not trail.get("routes"): raise HTTPException(409,"The trail-alignment job has no route")
        gpx = payload.get("gpx")
        if gpx is not None and not isinstance(gpx,str): raise HTTPException(422,"gpx must be the file's text")
        try:
            return service.finite(compare.compare(result,defaults.work_dir,trail=trail,gpx=gpx or None))
        except ValueError as exc:
            raise HTTPException(422,str(exc)) from exc

    @app.post("/api/jobs/{job_id}/cancel",status_code=202)
    def cancel_job(job_id:str):
        (job_dir(job_id)/"cancel").touch()
        return {"status":"cancellation_requested"}

    @app.get("/api/jobs/{job_id}/export/{format}")
    def export_job(job_id:str,format:str,label:str|None=None):
        directory = job_dir(job_id)
        if label not in (None,"preview"): raise HTTPException(422,"Unknown export label")
        prefix = "preview-" if label else ""
        if format=="settings": return FileResponse(directory/"settings.json",media_type="application/json",filename=prefix+"trail-settings.json")
        path = directory/"result.json"
        if not path.exists(): raise HTTPException(409,"No result yet")
        result = json.loads(path.read_text())
        if format=="json": return FileResponse(path,media_type="application/json",filename=prefix+"trail-result.json")
        if result.get("kind")==LEAST_EFFORT:  # written beside the result by least_effort.service
            files = {"geojson":("journey.geojson","application/geo+json"),"gpx":("journey.gpx","application/gpx+xml")}
            if format not in files: raise HTTPException(404,"Unknown export format")
            name,media = files[format]
            if not (directory/name).exists(): raise HTTPException(409,"No journey available")
            return FileResponse(directory/name,media_type=media,filename=prefix+name)
        if not any(r.get("validated") for r in result.get("routes",[])): raise HTTPException(409,"No validated route available")
        if format=="geojson": return Response(json.dumps(geojson(result)),media_type="application/geo+json",headers={"Content-Disposition":f"attachment; filename={prefix}routes.geojson"})
        if format=="gpx": return Response(gpx(result),media_type="application/gpx+xml",headers={"Content-Disposition":f"attachment; filename={prefix}routes.gpx"})
        raise HTTPException(404,"Unknown export format")

    static = Path(__file__).parent/"static"
    app.mount("/",StaticFiles(directory=static,html=True),name="interface")
    return app
