"""Public provider requests only; raw vintages quarantined, no canonical splice."""
import sys,time,datetime,traceback,urllib.request,urllib.error
from .common import *
def run(registry_name='ACQUISITION_ATTEMPTS.json'):
 dest=OUT/'source_evidence';dest.mkdir(exist_ok=True);registry=dest/registry_name
 if registry.exists():raise RuntimeError('Do not repeat failed transport requests')
 urls=[('VUSTX_yahoo_2024_2026H1.json','https://query1.finance.yahoo.com/v8/finance/chart/VUSTX?period1=1704067200&period2=1782864000&interval=1d&events=div%2Csplits&includeAdjustedClose=true')]
 urls += [(s+'_2024_2026H1.csv',f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}&cosd=2024-01-01&coed=2026-06-30') for s in ['VIXCLS','BAA10Y','T10Y2Y']]
 records=[]
 for name,url in urls:
  t0=time.perf_counter();row={'url':url,'query':'direct provider coverage/overlap request 2024-01-01..2026-06-30','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'file':name}
  try:
   request=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 (research coverage verification)'})
   with urllib.request.urlopen(request,timeout=20) as response:body=response.read();row['http_status']=response.status;row['content_type']=response.headers.get('Content-Type')
   (dest/name).write_bytes(body);row.update(status='acquired',bytes=len(body),sha256=sha(dest/name))
  except Exception as e:row.update(status='failed',error_type=type(e).__name__,error=str(e))
  row['seconds']=time.perf_counter()-t0;records.append(row);save(registry,records);print(json.dumps(row),flush=True)
 lookup=dest/('LOOKUP_'+registry_name)
 save(lookup,{'queries':[{'q':'site.statlect.com Dirichlet distribution mode alpha minus one'},{'q':'site.stern.nyu.edu Moreira Muir volatility managed portfolios pdf'},{'q':'site.fred.stlouisfed.org BAA10Y VIXCLS T10Y2Y'}],'tool':'web search batched call','result':'fatal connection failed before search results; no retry','no_1992_search':True,'source_budget_seconds_acquisition':sum(r['seconds'] for r in records),'equation_basis':'retained source plus direct algebra; no newly verified literature consensus'})
if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else 'ACQUISITION_ATTEMPTS.json')
