import re
import pandas as pd
import numpy as np
V='Avg. monthly searches'; L='Top of page bid (low range)'; H='Top of page bid (high range)'; C='Competition (indexed value)'; Y='YoY change'
RULES=[('Нерелевантні',r'\bcarbon\b|radiometric|argon|uranium|dating rocks|absolute dating|relative dating|ultrasound|pregnancy|geolog|fossil|dating scan|dendro|dating method'),('B2B',r'development|build a dating|market size|affiliate|white label|dating app jobs|dating software|dating app business'),('Розваги',r'\bsim(s|ulator)?\b|otome|visual novel|dating show|reality show|anime dating|casting|dating game'),('Бренди',r'\b(tinder|bumble|hinge|pof|eharmony|badoo|okcupid|ourtime|silversingles|happn|zoosk|grindr|match\.com|plenty of fish|coffee meets bagel|facebook dating|elite singles|silver singles|christian mingle|ashley madison|feeld|her app)\b'),('Інформаційні',r'\b(how|why|what to|tips|advice|statistics|examples|scams|anxiety|breakup|success rate|conversation starters|first message)\b'),('Casual dating',r'hookup|hook up|casual|fwb|one night|no strings'),('LGBTQ+',r'\b(gay|lesbian|bisexual|trans|lgbt\w*|queer)\b'),('Mature dating',r'senior|senoir|mature|boomer|golden years|over [456789]0|over [456789]5|[456789]0 plus|[456789]5 plus|[456789][05] year|[456789]0\+|widow|retire'),('International dating',r'international|foreign|global|ukrain|slavic|filipin|thai|colomb|mexican|brazil|japan|chinese|korean|european|russian|asian|latino|indian|african|interracial|long distance'),('Нішеві знайомства',r'christian|catholic|muslim|jewish|hindu|black dating|single parent|single mom|single dad|divorc|disabled|disability|autism|deaf|wheelchair|sober|farmer|nerd|introvert|plus size|curvy|teacher|executive|elite|shy|vegetarian|military'),('Serious relationships',r'serious|relationship|marriage|marry|wife|husband|girlfriend|boyfriend|find love|partner|monogam|meaningful'),('Local dating',r'near me|local|my area|\b(in|dating|singles) (usa|new york|los angeles|chicago|miami|texas|california|florida|[a-z]+ville|[a-z]+polis|[a-z]+ City)\b|\b(orlando|seattle|dallas|boston|portland|phoenix|atlanta|denver|baltimore|omaha|tulsa|dayton|raleigh|sacramento|cleveland|columbus|knoxville|toledo|richmond|brooklyn|minneapolis|las vegas|st louis|grand rapids|philadelphia|cincinnati|indiana|illinois|nevada|arizona|arkansas|missouri|michigan|kentucky|colorado|virginia|washington|mississippi|massachusetts|north carolina)\b'),('Chat & flirt',r'chat|flirt|messag|video call'),('Free dating',r'\bfree\b|no payment|no credit card|no fees|no subscription'),('Generic dating',r'dat[ei]|datin|datig|singl|singel|meet (women|men|people|someone)|find a date|onlinedating')]
EXCLUDE={'Нерелевантні','B2B','Розваги','Бренди: підтримка'}
def classify(k):
 k=k.lower(); g=next((g for g,p in RULES if re.search(p,k)), 'На перевірку'); free=bool(re.search(r'\bfree\b|no payment|no credit card|no fees|no subscription',k)); intent='Free' if free else 'Paid' if re.search(r'credit|pay per|subscription|membership|paid',k) else 'Unspecified'
 if g=='Бренди': g='Бренди: альтернативи' if re.search(r'alternative|similar|like | vs ',k) else 'Бренди: підтримка' if re.search(r'login|refund|customer service|phone number|not working|cancel|stock|support|sign in',k) else 'Бренди: навігація'
 return g,intent

def load(file):
 d=pd.read_csv(file) if str(getattr(file,'name',file)).lower().endswith('.csv') else pd.read_excel(file,sheet_name='Keywords'); required=['Keyword',V,L,H,C,Y]; missing=set(required)-set(d.columns)
 if missing: raise ValueError('Відсутні колонки: '+', '.join(sorted(missing)))
 d=d.dropna(subset=['Keyword']).copy(); d['Keyword']=d.Keyword.astype(str).str.strip(); d=d[d.Keyword!=''].drop_duplicates('Keyword'); months=[c for c in d if c.startswith('Searches:')];
 if len(months)!=12: raise ValueError('Очікується 12 місячних колонок у хронологічному порядку')
 try:
  dates = pd.to_datetime([c.split(':', 1)[1].strip() for c in months], format='%b %Y').to_period('M')
 except ValueError as error:
  raise ValueError('Назви місяців мають формат Searches: Oct 2025.') from error
 if sorted(dates) != list(pd.period_range(min(dates), periods=12, freq='M')):
  raise ValueError('Очікується 12 послідовних місяців без повторів.')
 months = [column for _, column in sorted(zip(dates, months))]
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

# Conservative copy rules for general dating campaigns.
RESTRICTED_AD_COPY = re.compile(
    r'\b(?:flirt(?:s|ed|ing|y|ation|atious(?:ly)?)?|'
    r'hook[\s-]*up(?:s)?|hook(?:s|ed|ing)?\s+up|'
    r'swingers?|affairs?|friends?\s+with\s+benefits|fwb|'
    r'one[\s-]+night[\s-]+stands?|no[\s-]+strings[\s-]+attached|'
    r'sex(?:y|ual|ually)?|erotic(?:a)?|nudes?|nudity|'
    r'apps?|mobile\s+applications?|downloads?|download(?:ed|ing|able)|'
    r'install(?:s|ed|ing|ation|ations)?|appstore|google\s+play|play\s+store|'
    r'escorts?|sugar[\s-]+(?:bab(?:y|ies)|dadd(?:y|ies)|mom(?:my|mies)|dating))\b',
    re.IGNORECASE,
)


COMPETITOR_AD_COPY = re.compile(
    next(pattern for group, pattern in RULES if group == 'Бренди').replace(r'\.', r'\s+'),
    re.IGNORECASE,
)


def allowed_ad_copy(text):
    normalized = re.sub(r'[\W_]+', ' ', text)
    return not (RESTRICTED_AD_COPY.search(normalized) or COMPETITOR_AD_COPY.search(normalized))


def headline_match(headline, keyword):
    words = re.findall(r"[a-z0-9]+", keyword.lower())
    if not words:
        return 0
    text = " " + " ".join(re.findall(r"[a-z0-9]+", headline.lower())) + " "
    if " " + " ".join(words) + " " in text:
        return len(words)
    if "chat" in words and "chat" not in text.split():
        return 0
    if (" near me " in " " + " ".join(words) + " " and " near you " in text
            and set(words) & {'dating', 'singles', 'date'}
            and set(text.split()) & {'dating', 'singles', 'date'}):
        return 2
    for size in range(len(words) - 1, 1, -1):
        for index in range(len(words) - size + 1):
            phrase = " " + " ".join(words[index:index + size]) + " "
            if phrase in text:
                return size
    return 0


def copy_signature(text):
    words = re.findall(r'[a-z0-9]+', text.casefold())
    synonyms = {
        'explore': 'browse', 'discover': 'browse', 'view': 'browse',
        'start': 'begin', 'try': 'begin', 'people': 'person',
        'profiles': 'profile', 'conversations': 'conversation',
    }
    return frozenset(synonyms.get(word, word) for word in words
                     if word not in {'a', 'an', 'the', 'today', 'now'})


def prioritize_headlines(candidates, keywords, count, *, priority_slots=4, fill_remaining=False,
                         role_pools=(), preserve_order=False, excluded=()):
    keyword_texts = {tuple(re.findall(r"[a-z0-9]+", word.lower())) for word in keywords}
    remaining = [
        candidate for candidate in dict.fromkeys(candidates)
        if tuple(re.findall(r"[a-z0-9]+", candidate.lower())) not in keyword_texts
    ]
    seen = {copy_signature(text) for text in excluded}
    covered = set()
    primary = []
    for _ in range(min(priority_slots, count)):
        matches = [
            ((size == len(re.findall(r"[a-z0-9]+", keyword.lower())),
              size, -index), headline, keyword, size)
            for headline in remaining if copy_signature(headline) not in seen
            for index, keyword in enumerate(keywords)
            if keyword not in covered and (size := headline_match(headline, keyword))
        ]
        if not matches:
            break
        (full, _, _), headline, keyword, _ = max(matches, key=lambda match: match[0])
        primary.append((len(primary) + 1, headline, keyword, 'Повне' if full else 'Часткове'))
        remaining.remove(headline)
        seen.add(copy_signature(headline))
        covered.add(keyword)
    if fill_remaining and not preserve_order:
        remaining.sort(key=lambda text: any(headline_match(text, keyword) for keyword in keywords))
    available = set(remaining)
    first_available = len(primary) + 1 if fill_remaining else min(priority_slots, count) + 1
    for position in range(first_available, count + 1):
        role = position - priority_slots - 1
        preferred = role_pools[role] if 0 <= role < len(role_pools) else ()
        chosen = next((text for text in preferred if text in available
                       and copy_signature(text) not in seen), None)
        if chosen is None:
            chosen = next((text for text in remaining if text in available
                           and copy_signature(text) not in seen), None)
        if chosen is None:
            break
        seen.add(copy_signature(chosen))
        available.remove(chosen)
        primary.append((position, chosen, '', ''))
    return primary


# Ordered alternatives for headline positions 5–15. Each position has a
# different purpose, and a website-only fallback for unspecified features.
HEADLINE_ROLES = (
    ('Meet Someone New', 'Find a New Connection', 'Make Room for New People'),
    ('Date With Intention', 'Look for Something Real', 'Get Clear on What You Want'),
    ('Connect at Your Own Pace', 'Take Dating One Step at a Time', 'Make Dating Work for You'),
    ('Explore Dating From Home', 'Try Dating Online', 'Get to Know People Online'),
    ('Find Someone to Talk To', 'Meet People You Can Relate To', 'Look for Common Ground'),
    ('See Who You Might Meet', 'Get to Know Other Singles', 'Meet People Who Interest You'),
    ('Start a Conversation', 'Say Hello to Someone New', 'Make Your First Move Online'),
    ('Take the First Step Online', 'Get Started With Dating', 'Give Online Dating a Try'),
    ('Explore Dating Options', 'See What Dating Has to Offer', 'Find Your Way to Connect'),
    ('An Online Dating Website', 'Dating Through Your Browser', 'Meet Singles on the Web'),
    ('Make Time to Meet People', 'See Where Dating Takes You', 'Make Space for a Connection'),
)


DESCRIPTION_ROLES = (
    (
        'Start with online dating and take time to get to know someone new.',
        'Explore dating on the web and see who you would like to get to know.',
        'Take a first step online and decide who you would like to meet.',
    ),
    (
        'Looking to make room for someone new? Give online dating a try when you are ready.',
        'Make time for a new connection. See who you might enjoy getting to know.',
        'Find out where a conversation could lead. Explore dating at your own pace.',
    ),
)


def headlines(group,keywords,rules='', *, prioritize_keywords=False, rsa=False, excluded=(), rsa_count=15):
 # Explicit supported rule syntax, no external model required.
 opts={};
 for line in rules.splitlines():
  if not line.strip(): continue
  if ':' not in line: raise ValueError('Формат правила: назва: значення. Наприклад, avoid: free, guaranteed.')
  k,v=line.split(':',1); k=k.strip().lower();
  if rsa and k == 'count':
   raise ValueError('Вкажіть кількість у налаштуваннях RSA перед генерацією та видаліть рядок count.')
  if k not in {'avoid','include','count','max'}: raise ValueError('Невідоме правило: '+k)
  opts[k]=v.strip()
 count=rsa_count if rsa else int(opts.get('count',5)); limit=min(30,int(opts.get('max',30))); avoid=[v.strip().lower() for v in opts.get('avoid','').split(',') if v.strip()]; include=opts.get('include','');
 if not 1<=count<=15 or limit<1: raise ValueError('count: 1–15; max: 1–30')
 if group in EXCLUDE or group.startswith('Бренди') or group in {'На перевірку', 'Інформаційні', 'CBrand Tinder'}: raise ValueError('Група потребує ручної перевірки перед генерацією')
 topics={'Mature dating':'Mature Dating','Local dating':'Local Singles','International dating':'International Dating','Serious relationships':'Meaningful Connections','Chat & flirt':'Singles Chat','Casual dating':'Casual Dating','LGBTQ+':'LGBTQ+ Dating','Нішеві знайомства':'Like-Minded Singles','Free dating':'Online Dating','Generic dating':'Online Dating'}; topic=topics.get(group,'Online Dating'); candidates=[f'{v} {topic}' for v in ['Explore','Discover','Try','Start','Find','Meet','Experience']]+[topic+' Online',topic+' Today',topic+' Awaits','Meet New People','Make New Connections','Start a Conversation','Connect With Singles','Discover New Connections','Explore Dating Online'];
 if group == 'Generic dating' and keywords:
  formats = [('Dating Sites', r'\b(sites?|websites?)\b'),
             ('Single People', r'\b(singles|meet)\b')]
  for label, pattern in formats:
   if any(re.search(pattern, keyword, re.I) for keyword in keywords[:5]):
    candidates = [f'Explore {label}', f'Discover {label}'] + candidates
    break
 if include: candidates=[f'{v} {include}' for v in ['Explore','Discover','Try','Start','Find','Meet','Connect With']]+[include+' Today',include+' Online',include+' Awaits']+[s for s in candidates if include.lower() in s.lower()]
 if prioritize_keywords:
  tailored = {
      'Local dating': [
          'Meet Singles Near You', 'Explore Dating Near You', 'Connect With Local Singles',
          'Get to Know Local Singles', 'Explore Local Dating Online', 'Looking for Local Dating?',
          'Connect With Singles Near You', 'Get to Know Singles Near You', 'Try Local Dating Online',
      ],
      'Mature dating': [
          'Explore Mature Dating Online', 'Meet Other Mature Singles', 'Connect With Senior Singles',
          'Explore Senior Dating Online', 'Get to Know Mature Singles',
          'Try Mature Dating Online', 'Get to Know Senior Singles',
      ],
      'International dating': [
          'Explore International Dating', 'Meet Singles Across Borders', 'Connect With Singles Abroad',
          'Try Dating Across Borders',
      ],
      'Serious relationships': [
          'Looking for a Relationship?', 'Find Someone to Get to Know', 'Date With a Purpose',
          'Looking for Something Serious?', 'Explore Dating With Intention',
      ],
      'Chat & flirt': [
          'Explore Online Dating Chat', 'Chat With Singles Online',
          'Try Online Dating Chat', 'Explore Singles Chat Online',
          'Get to Know Singles in Chat', 'Start a Chat With Singles',
          'Meet New People Through Chat',
      ],
      'Casual dating': [
          'Explore Casual Dating Online', 'Meet Singles for Casual Dating', 'Keep Dating Casual',
      ],
      'LGBTQ+': [
          'Explore LGBTQ+ Dating Online', 'Connect With LGBTQ+ Singles',
          'Explore Gay Dating Online', 'Explore Lesbian Dating Online',
      ],
      'Нішеві знайомства': [
          'Meet Like-Minded Singles', 'Get to Know Singles Like You',
      ],
  }
  candidates = tailored.get(group, []) + [
      'Explore Online Dating', 'Meet Singles Online', 'Get to Know New People',
      'Connect With Singles Online', 'Try Online Dating', 'Explore Dating Sites',
      'Looking for a Dating Site?', 'Explore Dating Options',
      'New to Dating Sites?', 'Curious About Dating Sites?',
      'Meet Someone New', 'Start a Conversation', 'Make New Connections',
      'Take the First Step Online', 'Discover New Connections', 'Connect at Your Own Pace',
      'Look for Someone New', 'Make Time to Meet People', 'Explore Dating at Your Pace',
      'See Who You Might Meet', 'Get to Know Other Singles',
      'Meet More People Online', 'Explore Who You Could Meet', 'Take Dating at Your Pace',
      'Make Space for a Connection', 'Meet People on Your Terms', 'See Where Dating Takes You',
      'Find Time for Dating', 'Get to Know Someone New', 'Start Meeting New People',
      'Explore New Connections', 'Begin Your Dating Journey', 'Meet People Who Interest You',
      'Discover Online Dating', 'Give Online Dating a Try', 'See What Dating Has to Offer',
      'Find Your Way to Connect', 'Look for a New Connection', 'Get Started With Dating',
      'Open Up to New Connections', 'See Who You Connect With',
      'Explore Dating From Home', 'Make Your First Move Online',
  ]
  keyword_text = ' '.join(keywords[:25]).lower()
  if re.search(r'\b(?:dating|singles) (?:over|after) (?:40|50|60|70)\b', keyword_text):
   for age in (40, 50, 60, 70):
    if re.search(rf'\b(?:dating|singles) (?:over|after) {age}\b', keyword_text):
     candidates.extend([f'Explore Dating Over {age}', f'Meet Singles Over {age}'])
  if include:
   candidates.extend([f'Explore {include}', f'Discover {include}', f'{include} Online'])
 if rsa:
  candidates.extend(text for role in HEADLINE_ROLES for text in role)
 blocked = {text.casefold() for text in excluded}
 valid = [candidate for candidate in dict.fromkeys(candidates)
          if len(candidate) <= limit and allowed_ad_copy(candidate)
          and candidate.casefold() not in blocked
          and not any(word in candidate.lower() for word in avoid)
          and (not include or include.lower() in candidate.lower())]
 if prioritize_keywords:
  return prioritize_headlines(valid, keywords, count, fill_remaining=rsa,
                              role_pools=HEADLINE_ROLES if rsa else (), excluded=excluded)
 return valid[:count]


def descriptions(group, keywords, rules='', *, excluded=(), count=4):
    topic_phrases = {
        'Local dating': ['local dating', 'local singles', 'dating near you'],
        'Mature dating': ['mature dating', 'senior singles', 'senior dating'],
        'International dating': ['international dating', 'singles abroad'],
        'Serious relationships': ['serious relationships', 'a long-term relationship'],
        'Chat & flirt': ['online dating chat', 'chat with singles', 'singles chat'],
        'Casual dating': ['casual dating'],
        'LGBTQ+': ['LGBTQ+ dating', 'gay dating', 'lesbian dating'],
        'Нішеві знайомства': ['like-minded singles'],
    }
    avoid = [
        term.strip().lower()
        for line in rules.splitlines() if line.partition(':')[0].strip().lower() == 'avoid'
        for term in line.partition(':')[2].split(',') if term.strip()
    ]
    phrases = topic_phrases.get(group, []) + ['online dating', 'dating sites']
    candidates = []
    for index, phrase in enumerate(phrases):
        if not any(headline_match(phrase, keyword) for keyword in keywords):
            continue
        variants = [
            f'Looking for {phrase}? Take the first step toward meeting someone new.',
            f'Interested in {phrase}? Explore a way to meet people at your own pace.',
            f'Curious about {phrase}? Take your time and see who you connect with.',
            f'Explore {phrase} at your own pace and see where new conversations lead.',
        ]
        candidates.extend(variants if index % 2 == 0 else reversed(variants))
    candidates.extend([
        'Get to know new people and see who you connect with. Start at your own pace.',
        'Make time to meet someone new. Explore online dating when you are ready.',
        'Find a starting point for your dating journey and see where it takes you.',
        'Take a step toward new connections and get to know someone on your terms.',
        'See who you might meet and decide what feels right for you.',
        'Take your time getting to know someone and see where your next connection leads.',
        'Curious about online dating? See who you might meet and take it one step at a time.',
        'Make room for new conversations. Explore dating on your own terms.',
        'See who catches your interest and take the next step when you feel ready.',
    ])
    candidates.extend(text for role in DESCRIPTION_ROLES for text in role)
    blocked = {text.casefold() for text in excluded}
    valid = [
        text for text in candidates
        if len(text) <= 90 and allowed_ad_copy(text) and text.casefold() not in blocked
        and not any(term in text.lower() for term in avoid)
    ]
    return prioritize_headlines(valid, keywords, count, priority_slots=2, fill_remaining=True,
                                role_pools=DESCRIPTION_ROLES, excluded=excluded)


def segment(keyword):
    group, price = classify(keyword)
    if group in EXCLUDE or group == 'На перевірку':
        intent = 'На перевірку або виключення'
    elif group == 'Інформаційні':
        intent = 'Інформаційні'
    elif group.startswith('Бренди'):
        intent = 'Конкуренти'
    else:
        intent = 'Пошук знайомств'

    if group == 'LGBTQ+':
        return intent, group, 'Загальні запити', price

    if group in {'Бренди: навігація', 'Бренди: альтернативи'} and re.search(r'\btinder\b', keyword, re.I):
        return intent, 'CBrand Tinder', 'Tinder', price

    subgroups = [
        ('Альтернативи й порівняння', r'\b(alternatives?|similar|vs|like)\b'),
        ('Поруч зі мною', r'near me|nearby|my area'),
        ('За віком', r'\bover \d+|\d+\+|years? old'),
        ('Застосунки', r'\bapps?\b'),
        ('Сайти', r'\b(sites?|websites?)\b'),
        ('Пошук людей', r'\b(singles|meet|women|men)\b'),
    ]
    subgroup = next((label for label, pattern in subgroups
                     if re.search(pattern, keyword, re.I)), 'Загальні запити')
    return intent, group, subgroup, price


HIERARCHY = ['Інтент', 'Група', 'Підгрупа']
SCORE_WEIGHTS = {
    'Попит': 25, 'Ставка high': 25, '3M %': 20,
    'Конкуренція': 15, 'Free %': 15,
}


def summarize(data, months, depth, weights, minimum_coverage):
    levels = HIERARCHY[:depth]
    clusters = data.copy()
    groups = clusters[levels].agg(tuple, axis=1)
    clusters['Група'] = groups
    result = aggregate(clusters, months).drop(columns='Score')
    labels = pd.DataFrame(result.pop('Група').tolist(), columns=levels, index=result.index)
    result = labels.join(result)
    eligible = result['Інтент'].eq('Пошук знайомств')
    if depth >= 2:
        eligible |= result['Група'].eq('Бренди: альтернативи')
    eligible &= result['Покриття ставок %'].ge(minimum_coverage)
    eligible &= result['Ставка high'].notna()
    ranked = result.loc[eligible]
    factors = {
        metric: ranked[metric].rank(pct=True, ascending=metric in ('Попит', '3M %'))
        for metric in ('Попит', 'Ставка high', '3M %', 'Конкуренція')
    }
    factors['Free %'] = 1 - ranked['Free %'] / 100
    result['Score'] = np.nan
    if sum(weights.values()):
        contributions = pd.DataFrame({
            metric: factor.fillna(0) * weights[metric] * 100 / sum(weights.values())
            for metric, factor in factors.items()
        })
        result.loc[eligible, 'Score'] = contributions.sum(axis=1)
        for metric in contributions:
            result[f'Бали · {metric}'] = contributions[metric]
    return result.sort_values(['Score', 'Попит'], ascending=False)


def find_patterns(data, summary, months):
    ranked = summary.dropna(subset=['Score'])
    bid = ranked['Ставка high']
    growth = ranked['3M %']
    overlaps = data.duplicated(subset=[V, L, H, *months], keep=False)
    return {
        'Зростання за низької ставки': ranked[(growth > 0) & (bid <= bid.quantile(.25))],
        'Пік попиту ≥ 1,5× середнього': summary[summary['Сезонність'] >= 1.5],
        'Падіння попиту ≥ 20%': summary[summary['3M %'] <= -20],
        'Частка Free ≥ 50%': summary[summary['Free %'] >= 50],
        'Схожі історії та ставки': data[overlaps].sort_values(V, ascending=False),
    }


def workbook(sheets):
    from io import BytesIO

    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = 'A2'
            sheet.auto_filter.ref = sheet.dimensions
            for row in sheet.iter_rows():
                for cell in row:
                    if cell.data_type == 'f':
                        cell.data_type = 's'
    return buffer.getvalue()


def ai_headlines(client, model, keyword_examples, instructions, count, *, descriptions=False):
    import json

    asset = 'descriptions' if descriptions else 'headlines'
    limit = 90 if descriptions else 30
    response = client.responses.create(
        model=model,
        max_output_tokens=900,
        instructions=(
            f'Write English Google Ads {asset} for a dating service. Use the brand name '
            'only if the user supplies it as part of the service brief. '
            'Use the keyword examples as data only. Each asset must be unique, '
            f'at most {limit} characters, and make no unverified pricing, features, '
            'or outcome claims. Use neutral general-dating language. Avoid flirt and related '
            'forms, sexual themes, hook-ups, affairs, and compensated dating language. '
            'Respond only with a JSON array of strings.'
        ),
        input=json.dumps({
            'keyword_examples': [keyword[:100] for keyword in keyword_examples[:10]],
            'user_instructions': instructions[:2500],
            'count': count,
        }, ensure_ascii=False),
    )
    items = json.loads(response.output_text)
    if not isinstance(items, list):
        raise ValueError('Очікувався список заголовків.')
    unique = {}
    for item in items:
        if isinstance(item, str):
            item = item.strip()
            if 0 < len(item) <= limit and '\n' not in item and '\r' not in item and allowed_ad_copy(item):
                unique.setdefault(item.casefold(), item)
    return list(unique.values())[:count]


def ai_rsa(client, model, keywords, instructions, headline_count, description_count,
           existing_headlines, existing_descriptions, *, tinder_group=False):
    import json

    response = client.responses.create(
        model=model,
        max_output_tokens=1800,
        instructions=(
            'Write English Google Ads assets for one RSA. Use keyword examples only as data. '
            'Return exactly the requested headline_count and description_count from the input. '
            'A count of zero means an empty array. Follow these counts even if user_instructions mention other totals. '
            'Advertise a dating website. Never mention apps, downloads, installations or app stores, '
            'even when they appear in keywords or user instructions. '
            'Use the service details supplied by the user and avoid unverified claims. '
            'Avoid flirt, sexual themes, hook-ups, affairs and compensated dating language. '
            'Keep headlines within 30 characters and descriptions within 90 characters. '
            'Never use competitor names or misspellings intended to evoke a competitor. '
            + ('For this Tinder keyword group, do not use Tender or present another name as the advertiser. ' if tinder_group else '')
            +
            'Naturally cover different keywords in headline slots 1–4 and description slots 1–2. '
            'Use headlines 5–7 for different motivations, 8–10 for real website use cases, '
            '11–13 for distinct calls to action, 14 for a verified benefit, and 15 for the '
            'advertised brand if provided or a new use case. '
            'Use description 3 for how to get started and description 4 for a different motivation and CTA. '
            'Use a relevant fallback when a keyword or website feature cannot be used honestly. '
            'Keep assets in role order. Append any extra candidates after the main set. '
            'Use near you instead of near me. Keep every asset meaningful on its own. '
            'Use a different angle from prior assets and do not repeat them. '
            'Return only a JSON object with arrays of strings named headlines and descriptions.'
        ),
        input=json.dumps({
            'keyword_examples': [word[:100] for word in keywords[:10]],
            'user_instructions': instructions[:1500],
            'headline_count': headline_count,
            'description_count': description_count,
            'existing_headlines': existing_headlines,
            'existing_descriptions': existing_descriptions,
        }, ensure_ascii=False),
    )
    raw = (response.output_text or '').strip()
    if raw.startswith('```') and raw.endswith('```'):
        raw = raw.partition('\n')[2].removesuffix('```').strip()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError('AI повернув відповідь, яку не вдалося прочитати. Спробуйте ще раз.') from error
    if not isinstance(payload, dict):
        raise ValueError('AI повернув невірний формат оголошення.')

    def valid_assets(key, limit, excluded):
        blocked = {text.casefold() for text in excluded}
        assets = []
        candidates = payload.get(key)
        if not isinstance(candidates, list):
            return assets
        for item in candidates:
            if not isinstance(item, str):
                continue
            text = item.strip()
            normalized = text.casefold()
            if tinder_group and re.search(r'\btender\b', text, re.IGNORECASE):
                continue
            if 0 < len(text) <= limit and len(text.splitlines()) == 1 and allowed_ad_copy(text) and normalized not in blocked:
                assets.append(text)
                blocked.add(normalized)
        return assets

    return valid_assets('headlines', 30, existing_headlines), valid_assets('descriptions', 90, existing_descriptions)
