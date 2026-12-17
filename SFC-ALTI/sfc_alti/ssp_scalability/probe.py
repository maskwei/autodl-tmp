"""Cost extrapolation is never evidence of completion."""
import statistics
from .config import DEPTHS


def predict(record):
    top, cls, *inner = record["layers"]
    assert top["layer"] == 11 and cls["layer"] == 10 and inner
    def cost(step, count):
        return step["layer_s"] - step["sampling_s"] + count*step["sampling_s"]/step["completed"]
    base = record["capture_s"] + cost(top,64) + cost(cls,32)
    extra = statistics.mean(cost(s,32) for s in inner)
    for d in DEPTHS:
        seconds = base+(d-2)*extra
        yield dict(key=record["key"], length=record["length"], rep=record["rep"], depth=d,
                   probe_depth=record["depth"], predicted_s=seconds, low_s=.75*seconds,
                   high_s=1.5*seconds, gpu_hours=seconds/3600)


def estimate(job, forecasts):
    n, d, rep = job["length"],job["depth"],job["rep"]
    if job["stage"] == "replay":
        return 800 if rep=="Dense" else 360
    if job["mode"] != "full":
        return (60 if rep=="Dense" else 35)*(n/128)**2.2*(d-1)/2
    if (n,d,rep) in forecasts:
        return forecasts[n,d,rep]["high_s"]
    # Conservative startup heuristic only, based on the two 41 observations.
    return (900 if rep=="Dense" else 390)*(n/104)**2.2*(d-1)/3
