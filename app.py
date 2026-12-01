import streamlit as st
from engine import *
st.set_page_config(page_title='Dating Semantic Lab',layout='wide'); st.title('Dating Semantic Lab'); st.caption('DatingsMatch · Google Ads · Аналіз семантики')
f=st.file_uploader('Завантажте Keyword Planner XLSX або CSV',type=['xlsx','csv'])
if not f: st.stop()
try: d,months=load(f); a=aggregate(d,months)
except Exception as e: st.error(str(e)); st.stop()
c=st.columns(3); c[0].metric('Ключові слова',len(d)); c[1].metric('Групи',len(a)); c[2].metric('Сумарний попит (raw)',f'{d[V].sum():,.0f}')
t1,t2,t3,t4=st.tabs(['Групи','Можливості','Динаміка','Headlines'])
with t1:
 st.dataframe(a.round(2),hide_index=True); groups=st.multiselect('Групи',a['Група'].tolist(),default=[]); subset=d[d['Група'].isin(groups)] if groups else d; st.dataframe(subset,hide_index=True); st.download_button('Експорт ключів CSV',subset.to_csv(index=False).encode('utf-8-sig'),'keywords.csv'); st.download_button('Експорт груп CSV',a.to_csv(index=False).encode('utf-8-sig'),'groups.csv')
with t2:
 st.caption('Score — відносний рейтинг гіпотез, не прогноз CPA або ROAS. Ставки не є фактичним CPC.'); st.dataframe(a.dropna(subset=['Score']).round(2),hide_index=True); b=a.dropna(subset=['Score']); st.write('Зростання + ставки нижче медіани'); st.dataframe(b[(b['3M %']>0)&(b['Ставка high']<b['Ставка high'].median())]); st.write('Високий Free intent (ризик монетизації)'); st.dataframe(a[a['Free %']>=50]); st.write('Виражена сезонність (пік / середнє ≥ 1.5)'); st.dataframe(a[a['Сезонність']>=1.5]); st.write('Можливе дублювання обсягів: однакова історія та ставки'); st.dataframe(d[d.duplicated(subset=[V,L,H]+months,keep=False)].sort_values(V,ascending=False))
with t3:
 gs=st.multiselect('Порівняти групи',a['Група'].tolist(),default=a['Група'].head(3).tolist()); st.line_chart(d[d['Група'].isin(gs)].groupby('Група')[months].sum().T)
with t4:
 g=st.selectbox('Семантична група',a['Група'].tolist()); keys=d[d['Група']==g].sort_values(V,ascending=False).Keyword.tolist(); st.write('Топ ключі: '+', '.join(keys[:10])); rules=st.text_area('Власні правила (одне на рядок)', 'avoid: free, guaranteed\ncount: 5\nmax: 30'); st.caption('Підтримуються avoid, include, count, max. Це шаблонний генератор, не LLM.');
 if st.button('Згенерувати'):
  try:
   hs=headlines(g,keys,rules); st.dataframe(pd.DataFrame({'Headline':hs,'Characters':[len(h) for h in hs]})); st.download_button('Експорт headlines','\n'.join(hs),'headlines.txt'); st.info('Перевірте відповідність посадковій сторінці та рекламним правилам перед запуском.')
  except Exception as e: st.error(str(e))
