import re
import pandas as pd
import numpy as np
V='Avg. monthly searches'; L='Top of page bid (low range)'; H='Top of page bid (high range)'; C='Competition (indexed value)'; Y='YoY change'
RULES=[('Нерелевантні',r'carbon|radiometric|argon|uranium|dating rocks|absolute dating|relative dating|ultrasound|pregnancy|geolog|fossil|dating scan|dendro|dating method'),('B2B',r'development|build a dating|market size|affiliate|white label|dating app jobs|dating software|dating app business'),('Розваги',r'\bsim(s|ulator)?\b|otome|visual novel|dating show|reality show|anime dating|casting|dating game'),('Бренди',r'\b(tinder|bumble|hinge|pof|eharmony|badoo|okcupid|ourtime|silversingles|happn|zoosk|grindr|match\.com|plenty of fish|coffee meets bagel|facebook dating|elite singles|silver singles|christian mingle|ashley madison|feeld|her app)\b'),('Інформаційні',r'\b(how|why|what to|tips|advice|statistics|examples|scams|anxiety|breakup|success rate|conversation starters|first message)\b'),('Casual dating',r'hookup|hook up|casual|fwb|one night|no strings'),('LGBTQ+',r'\b(gay|lesbian|bisexual|trans|lgbt\w*|queer)\b'),('Mature dating',r'senior|senoir|mature|boomer|golden years|over [456789]0|over [456789]5|[456789]0 plus|[456789]5 plus|[456789][05] year|[456789]0\+|widow|retire'),('International dating',r'international|foreign|global|ukrain|slavic|filipin|thai|colomb|mexican|brazil|japan|chinese|korean|european|russian|asian|latino|indian|african|interracial|long distance'),('Нішеві знайомства',r'christian|catholic|muslim|jewish|hindu|black dating|single parent|single mom|single dad|divorc|disabled|disability|autism|deaf|wheelchair|sober|farmer|nerd|introvert|plus size|curvy|teacher|executive|elite|shy|vegetarian|military'),('Serious relationships',r'serious|relationship|marriage|marry|wife|husband|girlfriend|boyfriend|find love|partner|monogam|meaningful'),('Local dating',r'near me|local|my area|\b(in|dating|singles) (usa|new york|los angeles|chicago|miami|texas|california|florida|[a-z]+ville|[a-z]+polis|[a-z]+ City)\b|\b(orlando|seattle|dallas|boston|portland|phoenix|atlanta|denver|baltimore|omaha|tulsa|dayton|raleigh|sacramento|cleveland|columbus|knoxville|toledo|richmond|brooklyn|minneapolis|las vegas|st louis|grand rapids|philadelphia|cincinnati|indiana|illinois|nevada|arizona|arkansas|missouri|michigan|kentucky|colorado|virginia|washington|mississippi|massachusetts|north carolina)\b'),('Chat & flirt',r'chat|flirt|messag|video call'),('Free dating',r'\bfree\b|no payment|no credit card|no fees|no subscription'),('Generic dating',r'dat[ei]|datin|datig|singl|singel|meet (women|men|people|someone)|find a date|onlinedating')]
EXCLUDE={'Нерелевантні','B2B','Розваги','Інформаційні'}
def classify(k):
 k=k.lower(); g=next((g for g,p in RULES if re.search(p,k)), 'На перевірку'); free=bool(re.search(r'\bfree\b|no payment|no credit card|no fees|no subscription',k)); intent='Free' if free else 'Paid' if re.search(r'credit|pay per|subscription|membership|paid',k) else 'Unspecified'
 if g=='Бренди': g='Бренди: альтернативи' if re.search(r'alternative|similar|like | vs ',k) else 'Бренди: підтримка' if re.search(r'login|refund|customer service|phone number|not working|cancel|stock|support|sign in',k) else 'Бренди: навігація'
 return g,intent

def load(file):
 d=pd.read_csv(file) if str(getattr(file,'name',file)).lower().endswith('.csv') else pd.read_excel(file,sheet_name='Keywords'); required=['Keyword',V,L,H,C,Y]; missing=set(required)-set(d.columns)
 if missing: raise ValueError('Відсутні колонки: '+', '.join(sorted(missing)))
 d=d.dropna(subset=['Keyword']).copy(); d['Keyword']=d.Keyword.astype(str).str.strip(); d=d[d.Keyword!=''].drop_duplicates('Keyword'); months=[c for c in d if c.startswith('Searches:')];
 if len(months)!=12: raise ValueError('Очікується 12 місячних колонок у хронологічному порядку')
 for c in [V,L,H,C,Y]+months: d[c]=pd.to_numeric(d[c],errors='coerce')
 d[['Група','Ціновий інтент']]=pd.DataFrame(d.Keyword.map(classify).tolist(),index=d.index); return d,months

def aggregate(d,months):
 def weighted(x,c):
  a=x[[V,c]].dropna(); return np.average(a[c],weights=a[V]) if a[V].sum()>0 else np.nan
 rows=[]
 for g,x in d.groupby('Група'):
  m=x[months].sum(); base=m.iloc[-4]; vol=x[V].sum(); free=x.loc[x['Ціновий інтент']=='Free',V].sum()/max(vol,1); rows.append({'Група':g,'Ключі':len(x),'Попит':vol,'Ставка low':weighted(x,L),'Ставка high':weighted(x,H),'Конкуренція':weighted(x,C),'3M %':100*(m.iloc[-1]/base-1) if base else np.nan,'YoY % (зваж.)':100*weighted(x,Y),'Пік':m.idxmax().replace('Searches: ',''),'Сезонність':m.max()/m.mean() if m.mean() else np.nan,'Покриття ставок %':100*x[[L,H]].notna().all(axis=1).mean(),'Free %':100*free})
 a=pd.DataFrame(rows); eligible=~a['Група'].isin(EXCLUDE|{'На перевірку','Бренди: підтримка','Бренди: навігація'}); a['Score']=np.nan
 b=a.loc[eligible]; score=100*(.25*b['Попит'].rank(pct=True)+.25*b['Ставка high'].rank(pct=True,ascending=False).fillna(0)+.20*b['3M %'].rank(pct=True).fillna(0)+.15*b['Конкуренція'].rank(pct=True,ascending=False).fillna(0)+.15*(1-b['Free %']/100)); a.loc[eligible,'Score']=score.where(b['Покриття ставок %']>=50); return a.sort_values('Score',ascending=False)

def headlines(group,keywords,rules=''):
 # Explicit supported rule syntax, no external model required.
 opts={};
 for line in rules.splitlines():
  if not line.strip(): continue
  if ':' not in line: raise ValueError('Правила: avoid: ..., include: ..., count: ..., max: ...')
  k,v=line.split(':',1); k=k.strip().lower();
  if k not in {'avoid','include','count','max'}: raise ValueError('Невідоме правило: '+k)
  opts[k]=v.strip()
 count=int(opts.get('count',5)); limit=min(30,int(opts.get('max',30))); avoid=[v.strip().lower() for v in opts.get('avoid','').split(',') if v.strip()]; include=opts.get('include','');
 if not 1<=count<=15 or limit<1: raise ValueError('count: 1–15; max: 1–30')
 if group in EXCLUDE or group.startswith('Бренди') or group=='На перевірку': raise ValueError('Група потребує ручної перевірки перед генерацією')
 topics={'Mature dating':'Mature Dating','Local dating':'Local Singles','International dating':'International Dating','Serious relationships':'Meaningful Connections','Chat & flirt':'Singles Chat','Casual dating':'Casual Dating','LGBTQ+':'LGBTQ+ Dating','Нішеві знайомства':'Like-Minded Singles','Free dating':'Online Dating','Generic dating':'Online Dating'}; topic=topics.get(group,'Online Dating'); candidates=[f'{v} {topic}' for v in ['Explore','Discover','Try','Start','Find','Meet','Experience']]+[topic+' Online',topic+' Today',topic+' Awaits','Meet New People','Make New Connections','Start a Conversation','Connect With Singles','Discover New Connections','Explore Dating Online'];
 if include: candidates=[f'{v} {include}' for v in ['Explore','Discover','Try','Start','Find','Meet','Connect With']]+[include+' Today',include+' Online',include+' Awaits']+[s for s in candidates if include.lower() in s.lower()]
 return list(dict.fromkeys(s for s in candidates if len(s)<=limit and not any(w in s.lower() for w in avoid) and (not include or include.lower() in s.lower())))[:count]
