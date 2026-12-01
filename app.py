from hashlib import sha256
from io import BytesIO
import os

import pandas as pd
import streamlit as st

from engine import (
    EXCLUDE, HIERARCHY, SCORE_WEIGHTS, V, ai_headlines, find_patterns, headlines, load,
    segment, summarize, workbook,
)


@st.cache_data(show_spinner=False)
def import_keywords(content, filename):
    source = BytesIO(content)
    source.name = filename
    data, months = load(source)
    if data.empty:
        raise ValueError('Файл не містить ключових слів.')
    data[[*HIERARCHY, 'Ціновий інтент']] = pd.DataFrame(
        data.Keyword.map(segment).tolist(), index=data.index,
    )
    return data.reset_index(drop=True), months


st.set_page_config(page_title='Dating Semantic Lab', layout='wide')
st.title('Dating Semantic Lab')
st.caption('DatingsMatch · Google Ads · Аналіз пошукового попиту')
source = st.file_uploader('Завантажте експорт Keyword Planner', type=['xlsx', 'csv'])
if source is None:
    st.info('Оберіть XLSX з аркушем Keywords або CSV з історією пошуку за 12 місяців.')
    st.stop()

content = source.getvalue()
dataset_id = sha256(content).hexdigest()
try:
    original, months = import_keywords(content, source.name)
except Exception as error:
    st.error(f'Не вдалося прочитати файл. {error}')
    st.stop()

with st.sidebar:
    st.header('Opportunity Score')
    weights = {
        metric: st.slider(label, 0, 100, weight, key=metric)
        for (metric, weight), label in zip(
            SCORE_WEIGHTS.items(),
            ['Попит', 'Низька ставка', 'Зростання', 'Низька конкуренція', 'Менша частка Free'],
        )
    }
    coverage = st.slider('Мінімальне покриття ставок, %', 0, 100, 50)
    if not sum(weights.values()):
        st.warning('Встановіть хоча б одну ненульову вагу.')

overview, editing, analysis, ads = st.tabs(
    ['Огляд', 'Редагування груп', 'Аналітика', 'Заголовки'],
)
with editing:
    st.caption('Зміни діють у поточній сесії та потрапляють до Excel.')
    editable = [*HIERARCHY, 'Ціновий інтент']
    assignments = st.data_editor(
        original[['Keyword', *editable]], disabled=['Keyword'], hide_index=True,
        key=f'editor-{dataset_id}',
        column_config={
            'Інтент': st.column_config.SelectboxColumn(
                options=sorted(set(original['Інтент']) | {
                    'Пошук знайомств', 'Конкуренти', 'На перевірку або виключення',
                }),
            ),
            'Ціновий інтент': st.column_config.SelectboxColumn(
                options=['Free', 'Paid', 'Unspecified'],
            ),
        },
    )
    data = original.copy()
    for label in editable:
        values = assignments[label].astype('string').str.strip()
        data[label] = values.mask(values.eq('')).fillna(original[label])

with overview:
    left, middle, right = st.columns(3)
    left.metric('Запити', len(data))
    middle.metric('Теми', data['Група'].nunique())
    right.metric('Сума оцінок місячного попиту', f'{data[V].sum():,.0f}')
    depth = st.radio('Рівень деталізації', [1, 2, 3], index=1, horizontal=True,
                     format_func=lambda value: HIERARCHY[value - 1])
    summary = summarize(data, months, depth, weights, coverage)
    st.dataframe(summary.round(2), hide_index=True)
    selected_groups = st.multiselect('Переглянути ключові слова за темами', sorted(data['Група'].unique()))
    if selected_groups:
        st.dataframe(data[data['Група'].isin(selected_groups)], hide_index=True)
    st.caption('Рядки Keyword Planner можуть мати спільний обсяг. Ставки є оцінками планувальника.')

with analysis:
    group_summary = summarize(data, months, 2, weights, coverage)
    patterns = find_patterns(data, group_summary, months)
    selected = st.selectbox('Закономірність', list(patterns))
    st.dataframe(patterns[selected].round(2), hide_index=True)
    options = sorted(data['Група'].unique())
    comparison = st.multiselect('Порівняти динаміку тем', options,
                                default=group_summary['Група'].drop_duplicates().head(3).tolist())
    if comparison:
        history = data[data['Група'].isin(comparison)].groupby('Група')[months].sum(min_count=1).T
        history.index = pd.to_datetime(history.index.str.removeprefix('Searches: '), format='%b %Y')
        st.line_chart(history)

with ads:
    options = list(data[HIERARCHY].drop_duplicates().itertuples(index=False, name=None))
    cluster = st.selectbox('Семантична підгрупа', options, format_func=' / '.join)
    mask = data[HIERARCHY].eq(pd.Series(cluster, index=HIERARCHY)).all(axis=1)
    samples = data.loc[mask].nlargest(10, V)['Keyword'].tolist()
    st.write(', '.join(samples))
    mode = st.radio('Режим', ['Шаблони', 'AI'], horizontal=True)
    is_ai = mode == 'AI'
    rules = st.text_area(
        'Власні інструкції' if is_ai else 'Правила шаблонів',
        '' if is_ai else 'avoid: free, guaranteed\ncount: 5\nmax: 30',
        placeholder='Наприклад, використай теплий тон та уникай окликів.',
        key=f'rules-{mode}',
    )
    count = st.number_input('Кількість заголовків AI', 1, 15, 5) if is_ai else 5
    if is_ai and not os.getenv('HEADLINES_MODEL'):
        st.info('Для AI адміністратор має налаштувати модель і ключ API.')
    output_context = (dataset_id, cluster, tuple(samples), mode, rules, count)
    if st.button('Згенерувати'):
        st.session_state.pop('headlines_result', None)
        try:
            if cluster[0] != 'Пошук знайомств' or cluster[1] in EXCLUDE or cluster[1].startswith('Бренди'):
                raise ValueError('Група потребує ручної перевірки перед генерацією.')
            if is_ai:
                model, key = os.getenv('HEADLINES_MODEL'), os.getenv('OPENAI_API_KEY')
                if not model or not key:
                    raise ValueError('AI-провайдер ще не налаштований.')
                from openai import OpenAI

                client = OpenAI(api_key=key, base_url=os.getenv('HEADLINES_API_BASE_URL'),
                                timeout=30, max_retries=0)
                result = ai_headlines(client, model, samples, rules, count)
            else:
                result = headlines(cluster[1], samples, rules)
            st.session_state['headlines_result'] = (output_context, result)
        except ValueError as error:
            st.warning(str(error))
        except Exception:
            st.error('Не вдалося отримати результат від AI-провайдера.')

    ads_table = pd.DataFrame(columns=['Headline', 'Символів'])
    saved = st.session_state.get('headlines_result')
    if saved and saved[0] == output_context:
        ads_table = pd.DataFrame({'Headline': saved[1], 'Символів': [len(h) for h in saved[1]]})
        if ads_table.empty:
            st.warning('Жоден варіант не пройшов перевірку. Спробуйте змінити інструкції.')
        else:
            st.dataframe(ads_table, hide_index=True)

with overview:
    sheets = {
        'Ключові слова': data,
        **{level: summarize(data, months, index, weights, coverage)
           for index, level in enumerate(HIERARCHY, 1)},
        **patterns,
        'Заголовки': ads_table.assign(**dict(zip(HIERARCHY, cluster))),
        'Налаштування': pd.DataFrame({
            'Параметр': [*weights, 'Покриття ставок, %'],
            'Значення': [*weights.values(), coverage],
        }),
    }
    st.download_button(
        'Завантажити Excel', workbook(sheets), 'dating-semantic-lab.xlsx',
        mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
    )
