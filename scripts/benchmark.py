"""Bounded local endpoint benchmark; run only against an authorized lab."""
import argparse, os, time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse
import httpx
import numpy as np

def main():
    p=argparse.ArgumentParser(); p.add_argument('--url',default='http://127.0.0.1:8000'); p.add_argument('--requests',type=int,default=100); p.add_argument('--workers',type=int,default=4); a=p.parse_args()
    if urlparse(a.url).hostname not in ('127.0.0.1','localhost','::1'): p.error('Benchmark restricted to local lab')
    if not 1<=a.requests<=1000 or not 1<=a.workers<=16: p.error('Limits: 1-1000 requests, 1-16 workers')
    row={'cpu_pct':85,'memory_pct':82,'disk_pct':73,'latency_ms':140,'error_rate_pct':4,'packet_loss_pct':2}
    client=httpx.Client(timeout=10,trust_env=False,headers={'X-API-Key':os.getenv('APP_API_KEY','')})
    def invoke(_):
        t=time.perf_counter()
        try: ok=client.post(a.url.rstrip('/')+'/predict',json=row).is_success
        except httpx.HTTPError: ok=False
        return (time.perf_counter()-t)*1000,ok
    t=time.perf_counter()
    with ThreadPoolExecutor(max_workers=a.workers) as pool: results=list(pool.map(invoke,range(a.requests)))
    elapsed=time.perf_counter()-t; client.close()
    times=[v for v,ok in results if ok]; failures=sum(not ok for _,ok in results)
    print({'requests':a.requests,'failures':failures,'successful_rps':round(len(times)/elapsed,2),'p50_ms':round(float(np.percentile(times,50)),2) if times else None,'p95_ms':round(float(np.percentile(times,95)),2) if times else None})
if __name__=='__main__': main()
