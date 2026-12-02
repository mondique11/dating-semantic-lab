from base64 import b64decode, b64encode
from hashlib import sha256
from io import BytesIO
import os

import pandas as pd
import streamlit as st

from engine import (
    C, EXCLUDE, H, HIERARCHY, L, SCORE_WEIGHTS, V, Y, ai_headlines, find_patterns, headlines, load, prioritize_headlines,
    segment, summarize, workbook,
)


COLUMN_HELP = {
    'Причина виключення': 'Тема запиту, через яку його виключено з аналізу.',
    'Criterion Type': 'Тип відповідності ключа в Google Ads: Exact, Phrase або Broad.',
    'Keyword': 'Пошуковий запит із Google Keyword Planner.',
    'Інтент': 'Загальна мета пошуку. Наприклад, знайти знайомства або конкретний сервіс конкурента.',
    'Група': 'Спільна тема запитів, наприклад локальні знайомства.',
    'Підгрупа': 'Уточнення всередині теми, наприклад пошук сайту або застосунку.',
    'Ціновий інтент': 'Free — запит про безкоштовний варіант. Paid — явна згадка оплати. Unspecified — ціна не уточнена.',
    'Currency': 'Валюта оцінок ставок у вихідному експорті.',
    V: 'Середня місячна кількість пошуків за даними Keyword Planner.',
    'Three month change': 'Зміна попиту між останнім місяцем і місяцем за три місяці до нього. 0,25 означає +25%.',
    Y: 'Зміна попиту проти того самого місяця торік. 0,25 означає +25%.',
    'Competition': 'Рівень конкуренції за запит за оцінкою Google: Low, Medium або High.',
    C: 'Індекс конкуренції рекламодавців від 0 до 100.',
    L: 'Нижня оцінка ставки для показу у верхній частині сторінки.',
    H: 'Верхня оцінка ставки для показу у верхній частині сторінки.',
    'Частка попиту, %': 'Частка сумарного попиту вибраної групи, яку формує цей запит.',
    'Фактор': 'Показник, який враховується в Opportunity Score.',
    'Внесок, бали': 'Фактичні бали фактора в рейтингу вибраної групи.',
    'Максимум, бали': 'Найбільший можливий внесок фактора за поточних ваг.',
    'Ключі': 'Кількість ключових слів у групі.',
    'Попит': 'Сума середніх місячних обсягів запитів у групі. Близькі варіанти можуть ділити один обсяг.',
    'Ставка low': 'Нижні оцінки ставок, зважені за місячним попитом. Пропуски виключено.',
    'Ставка high': 'Верхні оцінки ставок, зважені за місячним попитом. Пропуски виключено.',
    'Конкуренція': 'Середній індекс конкуренції, зважений за місячним попитом.',
    '3M %': 'Зміна сумарного попиту групи проти місяця за три місяці до останнього.',
    'YoY % (зваж.)': 'Зміна рік до року за окремими запитами, зважена за місячним попитом.',
    'Пік': 'Місяць найбільшого сумарного попиту групи.',
    'Сезонність': 'Піковий місячний попит, поділений на середній. 1,5 означає пік на 50% вище середнього.',
    'Покриття ставок %': 'Частка запитів у групі, для яких є обидві оцінки ставок.',
    'Free %': 'Частка місячного попиту групи, що припадає на запити з інтентом Free.',
    'Score': 'Рейтинг можливості від 0 до 100. Складається з балів факторів за вибраними вагами.',
    'Headline': 'Варіант рекламного заголовка англійською.',
    'Символів': 'Довжина заголовка з пробілами. Ліміт — 30 символів.',
}


def column_help(columns):
    config = {}
    for name in columns:
        description = COLUMN_HELP.get(name)
        if name.startswith('Searches:'):
            month = name.split(':', 1)[1].strip()
            description = f'Оцінка кількості пошуків за {month}. У тестовому файлі 0 означає менше ніж 10.'
        if name.startswith('Бали · '):
            factor = name.removeprefix('Бали · ')
            description = f'Внесок фактора «{factor}» у загальний Score з урахуванням його ваги.'
        if description:
            config[name] = st.column_config.Column(help=description)
    return config


def show_table(data):
    st.dataframe(data, hide_index=True, column_config=column_help(data.columns))


def show_group_card(data, summary, levels, weights, coverage):
    st.subheader('Картка групи')
    clusters = list(summary[levels].itertuples(index=False, name=None))
    cluster = st.selectbox('Група для детального перегляду', clusters, format_func=' / '.join)
    labels = pd.Series(cluster, index=levels)
    matching = data[data[levels].eq(labels).all(axis=1)]
    stats = summary.loc[summary[levels].eq(labels).all(axis=1)].iloc[0]

    def format_metric(value, spec):
        return format(value, spec) if pd.notna(value) else '—'

    row = st.columns(3)
    row[0].metric('Ключові слова', int(stats['Ключі']))
    row[1].metric('Місячний попит', format_metric(stats['Попит'], ',.0f'))
    row[2].metric('Зміна попиту за 3 місяці', format_metric(stats['3M %'], '+.1f') + '%' if pd.notna(stats['3M %']) else '—')
    row = st.columns(3)
    currencies = matching['Currency'].dropna().unique() if 'Currency' in matching else []
    bid_label = f'Верхня ставка, {currencies[0]}' if len(currencies) == 1 else 'Верхня ставка'
    row[0].metric(bid_label, format_metric(stats['Ставка high'], '.2f'))
    row[1].metric('Частка Free', f"{stats['Free %']:.1f}%")
    row[2].metric('Opportunity Score', format_metric(stats['Score'], '.1f'))

    top = matching[['Keyword', V]].nlargest(5, V).copy()
    volume = stats['Попит']
    top['Частка попиту, %'] = top[V].div(volume).mul(100) if volume > 0 else float('nan')
    demand, scoring = st.columns(2)
    with demand:
        st.markdown('**Що формує попит**')
        show_table(top.round(1))
        if volume > 0:
            st.caption(f'Ці запити формують {top[V].sum() / volume:.1%} попиту групи.')
    with scoring:
        st.markdown('**З чого складається Score**')
        if pd.notna(stats['Score']):
            total_weight = sum(weights.values())
            contributions = pd.DataFrame({
                'Фактор': ['Попит', 'Низька ставка', 'Зростання', 'Низька конкуренція', 'Менша частка Free'],
                'Внесок, бали': [stats[f'Бали · {factor}'] for factor in weights],
                'Максимум, бали': [100 * value / total_weight for value in weights.values()],
            })
            show_table(contributions.round(1))
        elif not sum(weights.values()):
            st.caption('Усі ваги дорівнюють нулю. Змініть їх у бічній панелі.')
        elif pd.isna(stats['Ставка high']) or stats['Покриття ставок %'] < coverage:
            st.caption(f"Недостатньо даних про ставки. Покриття групи — {stats['Покриття ставок %']:.0f}%.")
        else:
            st.caption('Для цього типу запитів рейтинг не розраховується.')

    if stats['Інтент'] == 'Пошук знайомств' and matching['Підгрупа'].eq('Поруч зі мною').any():
        nearby = matching['Підгрупа'].eq('Поруч зі мною').sum()
        hypothesis = (
            f'Виділити {nearby} локальних запитів із наміром знайти знайомства поруч '
            'в окрему групу оголошень та порівняти вартість цільової реєстрації '
            'з іншими запитами про локальні знайомства.'
        )
    elif stats['Інтент'] == 'Пошук знайомств' and stats['Free %'] >= 50:
        hypothesis = (
            'Тестувати Free-запити окремо. Порівняти вартість цільової реєстрації '
            'та частку покупців кредитів із запитами, де ціна не уточнена.'
        )
    elif stats['Інтент'] == 'Пошук знайомств':
        hypothesis = (
            'Почати з найпопулярніших релевантних запитів у картці, '
            'підготувати оголошення під їхню тему та виміряти вартість цільової реєстрації.'
        )
    elif stats['Група'] == 'Бренди: альтернативи':
        hypothesis = (
            'Виділити запити про альтернативи конкурентам в окремий тест. '
            'Порівняти вартість цільової реєстрації з небрендовою семантикою.'
        )
    else:
        hypothesis = 'Переглянути ключі вручну перед включенням до тесту пошукової кампанії.'
    st.markdown('**Гіпотеза для тесту**')
    st.write(hypothesis)


def campaign_plan(data, groups, dataset_id):
    key = f'builder-{dataset_id}'
    if key not in st.session_state:
        suggested = groups[
            groups['Інтент'].eq('Пошук знайомств') & groups['Score'].notna() & groups['Free %'].lt(50)
        ].head(3)
        initial = {}
        for index, (topic, subgroup) in enumerate(
            suggested[['Група', 'Підгрупа']].itertuples(index=False, name=None), start=1,
        ):
            match = (
                data['Інтент'].eq('Пошук знайомств')
                & data['Група'].eq(topic) & data['Підгрупа'].eq(subgroup)
            )
            initial[index] = {
                'name': f'{topic} / {subgroup}',
                'words': data.loc[match].sort_values(V, ascending=False)['Keyword'].tolist(),
            }
        st.session_state[key] = {'groups': initial, 'next_id': len(initial) + 1, 'revision': 0}

    builder = st.session_state[key]
    ad_groups = builder['groups']

    def add_group():
        group_id = builder['next_id']
        existing = {group['name'].casefold() for group in ad_groups.values()}
        while f'ad group {group_id}' in existing:
            group_id += 1
        ad_groups[group_id] = {'name': f'Ad group {group_id}', 'words': []}
        builder['next_id'] = group_id + 1
        builder['selection'] = group_id
        builder['revision'] += 1

    def remove_group(group_id):
        del ad_groups[group_id]
        builder['selection'] = next(iter(ad_groups), None)
        builder['revision'] += 1

    st.subheader('Конструктор кампанії')
    campaign = st.text_input('Назва пошукової кампанії', 'Search | Dating', key=f'campaign-{dataset_id}').strip()
    st.caption('До трьох стартових груп підібрано за Opportunity Score. План зберігається протягом сесії.')
    st.button('Додати групу оголошень', on_click=add_group, key=f'{key}-add')
    if not ad_groups:
        st.info('Додайте групу оголошень, щоб почати.')
        return {}

    group_ids = list(ad_groups)
    selection = builder.get('selection', group_ids[0])
    selected = st.selectbox(
        'Група оголошень для редагування', group_ids,
        index=group_ids.index(selection),
        format_func=lambda group_id: ad_groups[group_id]['name'],
        key=f"{key}-selected-{builder['revision']}",
    )
    builder['selection'] = selected
    current = ad_groups[selected]
    assignable = data.sort_values(V, ascending=False)['Keyword'].tolist()
    active = set(assignable)
    with st.form(f"{key}-edit-{selected}-{builder['revision']}"):
        name = st.text_input('Назва групи оголошень', current['name']).strip()
        words = st.multiselect(
            'Ключові слова групи', assignable, default=[word for word in current['words'] if word in active],
        )
        st.caption('Якщо ключ уже є в іншій групі, після збереження він переміститься до цієї.')
        if st.form_submit_button('Зберегти групу', type='primary'):
            duplicate = any(
                group_id != selected and group['name'].casefold() == name.casefold()
                for group_id, group in ad_groups.items()
            )
            if not name or duplicate:
                st.error('Вкажіть непорожню й унікальну назву групи.')
            else:
                moved = set(words)
                for group_id, group in ad_groups.items():
                    if group_id != selected:
                        group['words'] = [word for word in group['words'] if word not in moved]
                current.update(name=name, words=words)
                builder['revision'] += 1
                st.rerun()

    match_types = builder.setdefault('match_types', {})
    if current_words := [word for word in current['words'] if word in active]:
        st.markdown('**Типи відповідності ключів**')
        match_rows = pd.DataFrame({
            'Keyword': current_words,
            'Criterion Type': [match_types.get(word, 'Exact') for word in current_words],
        })
        with st.form(f"{key}-criterion-{selected}-{builder['revision']}"):
            edited = st.data_editor(
                match_rows, hide_index=True, disabled=['Keyword'],
                column_config={
                    'Criterion Type': st.column_config.SelectboxColumn(
                        options=['Exact', 'Phrase', 'Broad'], required=True,
                    ),
                },
            )
            if st.form_submit_button('Зберегти типи відповідності'):
                match_types.update(zip(edited['Keyword'], edited['Criterion Type']))
                builder['revision'] += 1
                st.rerun()

    st.button('Видалити групу з плану', on_click=remove_group, args=(selected,), key=f'{key}-remove')
    planned_groups, keyword_sets = [], []
    for group in ad_groups.values():
        included = data[data['Keyword'].isin(group['words'])].sort_values(V, ascending=False)
        volume = included[V].sum()
        free = included.loc[included['Ціновий інтент'].eq('Free'), V].sum()
        rationale = 'Перевірте, чи відповідає одне оголошення наміру цих запитів.'
        if included.empty:
            rationale = 'Додайте ключові слова до групи.'
        elif volume > 0 and free / volume >= .5:
            rationale = 'Переважає Free-інтент. Розгляньте окремий тест.'
        elif len(included) == 1:
            rationale = 'Один ключ. Перевірте, чи достатньо попиту для окремої групи.'
        planned_groups.append({
            'Кампанія': campaign, 'Група оголошень': group['name'],
            'Ключі': len(included), 'Попит': volume, 'Гіпотеза': rationale,
        })
        keyword_sets.append(included[['Keyword', V]].assign(
            Кампанія=campaign,
            **{
                'Група оголошень': group['name'],
                'Criterion Type': included['Keyword'].map(match_types).fillna('Exact'),
            },
        ))

    overview = pd.DataFrame(planned_groups)
    keywords = pd.concat(keyword_sets, ignore_index=True)[['Кампанія', 'Група оголошень', 'Keyword', 'Criterion Type', V]]
    st.markdown('**Структура кампанії**')
    show_table(overview.round(2))
    if not keywords.empty:
        st.markdown('**Ключові слова для запуску**')
        show_table(keywords)
    if not campaign:
        st.info('Вкажіть назву кампанії, щоб додати план до Excel.')
        return {}
    return {'План кампанії': overview, 'Ключі кампанії': keywords}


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


def show_footer(*, fill_screen=True):
    footer_class = "dsl-footer dsl-footer-bottom" if fill_screen else "dsl-footer"
    st.html(f"""
        <footer class="{footer_class}">
            <span class="dsl-brand-mark" aria-hidden="true"></span>
            <span>Dating Semantic Lab</span>
            <span>Developed by Vadym Kuznetsov</span>
            <span>© 2026</span>
        </footer>
    """)


def open_upload():
    st.query_params['view'] = 'upload'


def open_home():
    st.query_params.pop('view', None)


st.set_page_config(page_title='Dating Semantic Lab', layout='wide')
upload_view = st.query_params.get('view') == 'upload'

st.html("""
    <style>
        [data-testid="stThemeSwitcher"],
        [data-testid="stThemeSwitcher"] + [data-testid="stMainMenuDivider"] {
            display: none;
        }
        .st-key-site_header {
            padding: clamp(.75rem, 2vw, 1.25rem);
            border: 1px solid rgba(126, 103, 215, .28);
            border-radius: 1.15rem;
            background: linear-gradient(112deg, rgba(123, 90, 230, .15), transparent 65%);
        }
        .stMainBlockContainer:has(.dsl-footer-bottom) {
            display: flex;
            flex-direction: column;
            min-height: 100dvh;
            padding-bottom: 1.25rem;
        }
        .stMainBlockContainer:has(.dsl-footer-bottom) > [data-testid="stVerticalBlock"] {
            flex: 1 0 auto;
        }
        [data-testid="stElementContainer"]:has(.dsl-footer-bottom) {
            margin-top: auto;
        }
        .dsl-footer {
            display: flex; flex-direction: column; align-items: center; gap: .35rem;
            text-align: center;
            padding: .8rem 1rem; font-size: .85rem;
            border: 1px solid rgba(126, 103, 215, .28);
            border-radius: 1.15rem;
            background: linear-gradient(112deg, transparent, rgba(123, 90, 230, .15));
        }
        .dsl-footer .dsl-brand-mark { flex: none; width: 2.65rem; zoom: .64; }
        .dsl-brand { display: flex; align-items: center; gap: .85rem; }
        @media (max-width: 640px) {
            .st-key-site_header [data-testid="stHorizontalBlock"] {
                flex-direction: column;
                align-items: center;
                gap: .5rem;
            }
            .st-key-site_header [data-testid="stColumn"] {
                flex: none;
                width: 100%;
                min-width: 0;
            }
            .st-key-site_header [data-testid="stColumn"]:nth-child(2) {
                width: auto;
            }
            .dsl-brand { justify-content: center; text-align: center; }
        }
        .dsl-brand h1 {
            padding: 0; margin: 0;
            font-size: clamp(1.25rem, 3vw, 1.9rem);
            line-height: 1.12; letter-spacing: -.04em;
        }
        .dsl-brand-mark {
            flex: 0 0 2.65rem; height: 2.65rem; border-radius: .85rem;
            background:
                radial-gradient(circle at 30% 53%, #fff 0 3px, transparent 4px),
                radial-gradient(circle at 64% 29%, #fff 0 3px, transparent 4px),
                radial-gradient(circle at 67% 70%, #fff 0 3px, transparent 4px),
                linear-gradient(145deg, #5339b3, #9967dd);
        }
    </style>
""")
with st.container(key='site_header'):
    brand, navigation = st.columns([4, 1], vertical_alignment='center')
    brand.html("""
        <header class="dsl-brand">
            <span class="dsl-brand-mark" aria-hidden="true"></span>
            <h1>Dating Semantic Lab</h1>
        </header>
    """)
    if upload_view:
        navigation.button('На головну', on_click=open_home, width='stretch')

if not upload_view:
    st.html("""
        <style>
            .st-key-home_intro { min-height: 56vh; justify-content: center; align-items: center; }
            .st-key-home_intro h2 { margin: 0; padding: 0; }
        </style>
    """)
    with st.container(key='home_intro'):
        st.html("""
            <div style="text-align: center">
                <h2>Аналіз пошукової семантики</h2>
                <p>Згрупуйте ключові слова з Google Keyword Planner і підготуйте план кампанії.</p>
            </div>
        """)
        st.button('Завантажити файл', type='primary', on_click=open_upload)
    show_footer(fill_screen=False)
    st.stop()

CACHE_LIMIT = 2 * 1024 * 1024
browser_file = st.components.v2.component(
    'last_keyword_planner_file',
    js=r'''
export default function ({ data, setStateValue }) {
    const storageKey = "dating-semantic-lab:last-keyword-planner-file:v1";
    try {
        if (data.clear) {
            localStorage.removeItem(storageKey);
            setStateValue("restore", { file: null });
        } else if (data.file) {
            const encoded = JSON.stringify(data.file);
            if (localStorage.getItem(storageKey) !== encoded) {
                localStorage.setItem(storageKey, encoded);
            }
            setStateValue("restore", { file: data.file });
        } else if (!data.initialized) {
            const saved = localStorage.getItem(storageKey);
            setStateValue("restore", { file: saved ? JSON.parse(saved) : null });
        }
    } catch {
        setStateValue("restore", { file: null, unavailable: true });
    }
}
''',
)

upload_key = st.session_state.get('upload_key', 0)
stored = st.session_state.get('keyword-file-storage', {}).get('restore')
clear = st.session_state.pop('clear_keyword_file', False)


def clear_keyword_file():
    st.session_state['upload_key'] = upload_key + 1
    st.session_state['clear_keyword_file'] = True
    st.session_state.pop('headlines_result', None)


upload_column, clear_column = st.columns([5, 1], vertical_alignment='bottom')
with upload_column:
    source = st.file_uploader(
        'Завантажте експорт Keyword Planner', type=['xlsx', 'csv'],
        key=f'keyword-planner-{upload_key}',
    )
with clear_column:
    st.button(
        'Очистити файл',
        on_click=clear_keyword_file,
        disabled=source is None and (clear or not (stored and stored.get('file'))),
        help='Прибирає файл з аналізу та видаляє його з пам’яті цього браузера.',
        width='stretch',
    )

content = None
filename = None
original = None
if source is not None:
    filename, content = source.name, source.getvalue()
elif not clear and stored and stored.get('file'):
    saved = stored['file']
    try:
        filename = saved['name']
        encoded = saved['content']
        if len(encoded) <= ((CACHE_LIMIT + 2) // 3) * 4:
            content = b64decode(encoded, validate=True)
    except (KeyError, TypeError, ValueError):
        st.warning('Не вдалося відновити збережений файл. Завантажте його знову.')

uploaded = None
if content is not None:
    try:
        original, months = import_keywords(content, filename)
        if source is not None and len(content) <= CACHE_LIMIT:
            candidate = {'name': filename, 'content': b64encode(content).decode('ascii')}
            if not stored or (not stored.get('unavailable') and stored.get('file') != candidate):
                uploaded = candidate
    except Exception as error:
        st.error(f'Не вдалося прочитати файл. {error}')

browser_file(
    key='keyword-file-storage',
    data={'file': uploaded, 'clear': clear, 'initialized': stored is not None},
    on_restore_change=lambda: None,
)

if stored and stored.get('unavailable'):
    st.caption('Збереження файлу в цьому браузері недоступне.')
elif source is not None and content is not None and len(content) > CACHE_LIMIT:
    st.caption('Файли понад 2 МБ можна аналізувати, але вони не зберігаються після оновлення сторінки.')
elif source is None and original is not None:
    st.caption(f'Відновлено з браузера: {filename}')


if original is None:
    if content is None:
        st.info('Оберіть XLSX з аркушем Keywords або CSV з історією пошуку за 12 місяців.')
    show_footer()
    st.stop()
dataset_id = sha256(content).hexdigest()

minimum_coverage_key = 'score-minimum-coverage'
score_defaults = {**SCORE_WEIGHTS, minimum_coverage_key: 50}


def reset_score_settings():
    st.session_state.update(score_defaults)


with st.sidebar:
    st.header('Opportunity Score')
    for key, value in score_defaults.items():
        st.session_state.setdefault(key, value)
    weights = {
        metric: st.slider(f'{label} · типово {weight}', 0, 100, key=metric)
        for (metric, weight), label in zip(
            SCORE_WEIGHTS.items(),
            ['Попит', 'Низька ставка', 'Зростання', 'Низька конкуренція', 'Менша частка Free'],
        )
    }
    coverage = st.slider(
        'Мінімальне покриття ставок · типово 50%', 0, 100,
        key=minimum_coverage_key,
    )
    st.button('Відновити типові налаштування', on_click=reset_score_settings)
    if not sum(weights.values()):
        st.warning('Встановіть хоча б одну ненульову вагу.')

overview, editing, analysis, campaign_tab, ads, negatives_tab = st.tabs(
    ['Огляд', 'Редагування груп', 'Аналітика', 'План кампанії', 'Заголовки', 'Нерелевантні запити'],
)
with editing:
    st.caption('Зміни діють у поточній сесії та потрапляють до Excel. Щоб виключити запит, виберіть інтент «На перевірку або виключення».')
    editable = [*HIERARCHY, 'Ціновий інтент']
    assignments = st.data_editor(
        original[['Keyword', *editable]], disabled=['Keyword'], hide_index=True,
        key=f'editor-{dataset_id}',
        column_config={
            **column_help(['Keyword', *editable]),
            'Інтент': st.column_config.SelectboxColumn(
                help=COLUMN_HELP['Інтент'],
                options=sorted(set(original['Інтент']) | {
                    'Пошук знайомств', 'Конкуренти', 'На перевірку або виключення',
                }),
            ),
            'Ціновий інтент': st.column_config.SelectboxColumn(
                help=COLUMN_HELP['Ціновий інтент'],
                options=['Free', 'Paid', 'Unspecified'],
            ),
        },
    )
    data = original.copy()
    for label in editable:
        values = assignments[label].astype('string').str.strip()
        data[label] = values.mask(values.eq('')).fillna(original[label])

excluded = data['Інтент'].eq('На перевірку або виключення')
negative_words = (
    data.loc[excluded, ['Keyword', 'Група']]
    .rename(columns={'Група': 'Причина виключення'})
    .sort_values(['Причина виключення', 'Keyword'], ignore_index=True)
)
data = data.loc[~excluded]

with negatives_tab:
    st.caption(f'Виключено з аналізу: {len(negative_words)} запитів.')
    if negative_words.empty:
        st.info('У цьому файлі немає запитів, виключених з аналізу.')
    else:
        show_table(negative_words)

with overview:
    left, middle, right = st.columns(3)
    left.metric('Усього ключових слів', len(original))
    left.caption(f'В аналізі: {len(data)} · Нерелевантні: {len(negative_words)}')
    middle.metric('Теми', data['Група'].nunique())
    right.metric('Сума оцінок місячного попиту', f'{data[V].sum():,.0f}')

if data.empty:
    with overview:
        st.info('Усі запити виключено з аналізу. Перегляньте їх у вкладці «Нерелевантні запити».')
        st.download_button(
            'Завантажити Excel', workbook({'Мінус-слова': negative_words}),
            'dating-semantic-lab.xlsx',
            mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        )
    show_footer()
    st.stop()

with overview:
    depth = st.radio('Рівень деталізації', [1, 2, 3], index=1, horizontal=True,
                     format_func=lambda value: HIERARCHY[value - 1])
    summary = summarize(data, months, depth, weights, coverage)
    show_table(summary.round(2))
    card_depth = max(2, depth)
    card_summary = summary if card_depth == depth else summarize(data, months, card_depth, weights, coverage)
    show_group_card(data, card_summary, HIERARCHY[:card_depth], weights, coverage)
    selected_groups = st.multiselect('Переглянути ключові слова за темами', sorted(data['Група'].unique()))
    if selected_groups:
        show_table(data[data['Група'].isin(selected_groups)])
    st.caption('Рядки Keyword Planner можуть мати спільний обсяг. Ставки є оцінками планувальника.')

with analysis:
    group_summary = summarize(data, months, 2, weights, coverage)
    patterns = find_patterns(data, group_summary, months)
    selected = st.selectbox('Закономірність', list(patterns))
    show_table(patterns[selected].round(2))
    options = sorted(data['Група'].unique())
    comparison = st.multiselect('Порівняти динаміку тем', options,
                                default=group_summary['Група'].drop_duplicates().head(3).tolist())
    if comparison:
        history = data[data['Група'].isin(comparison)].groupby('Група')[months].sum(min_count=1).T
        history.index = pd.to_datetime(history.index.str.removeprefix('Searches: '), format='%b %Y')
        st.line_chart(history)

with campaign_tab:
    subgroup_summary = summarize(data, months, 3, weights, coverage)
    plan_sheets = campaign_plan(data, subgroup_summary, dataset_id)

with ads:
    planned = plan_sheets.get('Ключі кампанії')
    has_plan = planned is not None and not planned.empty
    source_type = st.radio(
        'Джерело ключів', ['Група з плану кампанії', 'Семантична підгрупа'] if has_plan
        else ['Семантична підгрупа'], horizontal=True,
    )
    selected_ad_group = ''
    if source_type == 'Група з плану кампанії':
        selected_ad_group = st.selectbox('Група оголошень', planned['Група оголошень'].unique())
        words = planned.loc[planned['Група оголошень'].eq(selected_ad_group), 'Keyword']
        selected_data = data[data['Keyword'].isin(words)].sort_values(V, ascending=False)
        cluster = tuple(selected_data[HIERARCHY].iloc[0])
    else:
        options = list(data[HIERARCHY].drop_duplicates().itertuples(index=False, name=None))
        cluster = st.selectbox('Семантична підгрупа', options, format_func=' / '.join)
        mask = data[HIERARCHY].eq(pd.Series(cluster, index=HIERARCHY)).all(axis=1)
        selected_data = data.loc[mask].sort_values(V, ascending=False)
    keywords = selected_data['Keyword'].tolist()
    samples = keywords[:10]
    st.caption('Позиції 1–4 зарезервовано для заголовків із повним або частковим входженням ключових слів.')
    st.write(', '.join(samples))
    mode = st.radio('Режим', ['Шаблони', 'AI'], horizontal=True)
    is_ai = mode == 'AI'
    rules = st.text_area(
        'Власні інструкції' if is_ai else 'Правила шаблонів',
        '' if is_ai else 'avoid: free, guaranteed\ncount: 5\nmax: 30',
        placeholder='Наприклад, вкажи назву сервісу, особливості пропозиції та бажаний тон.',
        key=f'rules-{mode}',
    )
    count = st.number_input('Кількість заголовків AI', 1, 15, 5) if is_ai else 5
    if is_ai and not os.getenv('HEADLINES_MODEL'):
        st.info('Для AI адміністратор має налаштувати модель і ключ API.')
    output_context = (dataset_id, selected_ad_group, cluster, tuple(keywords), mode, rules, count)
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
                prompt = (
                    'Prioritize up to the first four headlines for full keyword phrases or '
                    'contiguous fragments of at least two words. Cover distinct keywords when possible.\n'
                    + rules
                )
                result = prioritize_headlines(ai_headlines(client, model, samples, prompt, count), keywords, count)
            else:
                result = headlines(cluster[1], keywords, rules, prioritize_keywords=True)
            st.session_state['headlines_result'] = (output_context, result)
        except ValueError as error:
            st.warning(str(error))
        except Exception:
            st.error('Не вдалося отримати результат від AI-провайдера.')

    columns = ['Позиція', 'Headline', 'Keyword', 'Покриття ключа']
    ads_table = pd.DataFrame(columns=[*columns, 'Символів'])
    saved = st.session_state.get('headlines_result')
    if saved and saved[0] == output_context:
        ads_table = pd.DataFrame(saved[1], columns=columns)
        ads_table['Символів'] = ads_table['Headline'].str.len()
        requested = count if is_ai else next(
            (int(line.split(':', 1)[1]) for line in reversed(rules.splitlines())
             if line.partition(':')[0].strip().lower() == 'count'), 5,
        )
        matched = ads_table['Покриття ключа'].ne('').sum()
        if matched < min(4, requested):
            st.warning(f'Знайдено {matched} із {min(4, requested)} заголовків із входженням ключів. '
                       'Решту перших позицій залишено порожніми.')
        if ads_table.empty:
            st.warning('Жоден варіант не пройшов перевірку. Спробуйте змінити інструкції.')
        else:
            show_table(ads_table)

with overview:
    sheets = {
        'Ключові слова': data,
        'Мінус-слова': negative_words,
        **{level: summarize(data, months, index, weights, coverage)
           for index, level in enumerate(HIERARCHY, 1)},
        **patterns,
        **plan_sheets,
        'Заголовки': ads_table.assign(**{'Група оголошень': selected_ad_group, **dict(zip(HIERARCHY, cluster))}),
        'Налаштування': pd.DataFrame({
            'Параметр': [*weights, 'Покриття ставок, %'],
            'Значення': [*weights.values(), coverage],
        }),
    }
    st.download_button(
        'Завантажити Excel', workbook(sheets), 'dating-semantic-lab.xlsx',
        mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
    )

show_footer()
