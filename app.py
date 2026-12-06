from threading import Lock
from time import monotonic
from base64 import b64decode, b64encode
from hashlib import sha256
from io import BytesIO
import json
import os
import re
from secrets import token_urlsafe
from urllib.error import URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st

from engine import (
    C, EXCLUDE, H, HIERARCHY, L, SCORE_WEIGHTS, V, Y, ai_rsa, descriptions, find_patterns, headlines, load, prioritize_headlines,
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


def exclude_checked_keywords(editor_key, exclusion_key, keywords):
    edits = st.session_state[editor_key]['edited_rows']
    excluded = st.session_state.setdefault(exclusion_key, set())
    excluded.update(keywords[index] for index, row in edits.items() if row.get('До мінус-слів'))


def show_group_card(data, summary, levels, weights, coverage, exclusion_key):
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

    show_all = st.checkbox('Показати всі ключові слова групи') if len(matching) > 5 else False
    currency_columns = ['Currency'] if len(currencies) > 1 else []
    keywords = matching[['Keyword', V, L, H, *currency_columns]].sort_values(
        V, ascending=False, kind='stable',
    )
    visible = (keywords if show_all else keywords.head(5)).copy()
    volume = stats['Попит']
    visible['Частка попиту, %'] = visible[V].div(volume).mul(100).round(1) if volume > 0 else float('nan')
    currency_suffix = f', {currencies[0]}' if len(currencies) == 1 else ''
    demand, scoring = st.columns(2)
    with demand:
        st.markdown('**Що формує попит**')
        keywords_shown = tuple(visible['Keyword'])
        editor_id = sha256(repr(keywords_shown).encode()).hexdigest()
        editor_key = f'{exclusion_key}-demand-{editor_id}'
        st.data_editor(
            visible.assign(**{'До мінус-слів': False}), hide_index=True,
            disabled=list(visible.columns), key=editor_key,
            on_change=exclude_checked_keywords,
            args=(editor_key, exclusion_key, keywords_shown),
            column_config={
                **column_help(visible.columns),
                'До мінус-слів': st.column_config.CheckboxColumn(
                    help='Виключити ключове слово з аналізу та плану кампанії.',
                ),
                L: st.column_config.NumberColumn(
                    f'CPC · нижня оцінка{currency_suffix}', format='%.2f', help=COLUMN_HELP[L],
                ),
                H: st.column_config.NumberColumn(
                    f'CPC · верхня оцінка{currency_suffix}', format='%.2f', help=COLUMN_HELP[H],
                ),
            },
        )
        if volume > 0:
            st.caption(f'Ці запити формують {visible[V].sum() / volume:.1%} попиту групи.')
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


CAMPAIGN_INTENTS = ('Пошук знайомств', 'Конкуренти')


def campaign_plan(data, groups, dataset_id):
    candidates = groups[groups['Інтент'].isin(CAMPAIGN_INTENTS)].reset_index(drop=True)
    if candidates.empty:
        st.info('У файлі немає груп з інтентами «Пошук знайомств» або «Конкуренти».')
        return {}

    st.caption('Оберіть готові групи оголошень. Ключові слова додаються автоматично з відповідних підгруп аналізу.')
    campaign = st.text_input('Назва пошукової кампанії', 'Search | Dating', key=f'campaign-{dataset_id}').strip()
    paths = list(candidates[['Група', 'Підгрупа']].itertuples(index=False, name=None))
    early_tests = candidates[
        candidates['Інтент'].eq('Пошук знайомств') & candidates['Score'].notna() & candidates['Free %'].lt(50)
    ]
    defaults = [paths[i] for i in early_tests.index[:3]]
    selected = st.multiselect(
        'Групи оголошень', paths, default=defaults,
        format_func=' / '.join, key=f'campaign-groups-{dataset_id}',
    )
    if not campaign or not selected:
        st.info('Вкажіть назву кампанії та виберіть групи оголошень.')
        return {}

    campaign_by_group = {}
    with st.expander('Розподіл груп між кампаніями'):
        st.caption('Залиште поле порожнім для основної кампанії. Вкажіть однакову назву для груп, які мають бути в іншій спільній кампанії.')
        for path in selected:
            group_id = sha256(repr(path).encode()).hexdigest()
            campaign_override = st.text_input(
                ' / '.join(path), placeholder=campaign,
                key=f'campaign-for-group-{dataset_id}-{group_id}',
            ).strip()
            campaign_by_group[path] = campaign_override or campaign

    grouped_as_skag = st.multiselect(
        'Семантичні групи для SKAG', selected, format_func=' / '.join,
        key=f'campaign-skag-{dataset_id}',
        help='Для кожного ключового слова у вибраній семантичній групі створюється окрема група оголошень.',
    )

    by_path = data[data['Інтент'].isin(CAMPAIGN_INTENTS)].groupby(['Група', 'Підгрупа'], sort=False)
    keyword_sets = []
    planned_groups = []
    clusters = {}
    match_options = ['Exact', 'Phrase', 'Broad']
    legacy_types = st.session_state.get(f'campaign-match-types-{dataset_id}', {})
    group_types = st.session_state.setdefault(f'campaign-group-match-types-{dataset_id}', {})
    overrides = st.session_state.setdefault(f'campaign-keyword-match-types-{dataset_id}', {})
    revisions = st.session_state.setdefault(f'campaign-match-editor-revisions-{dataset_id}', {})

    def criterion_types(path, keywords):
        if path in group_types:
            return keywords.map(overrides.get(path, {})).fillna(group_types[path])
        return keywords.map(overrides.get(path, {})).fillna(keywords.map(legacy_types)).fillna('Exact')

    with st.expander('Типи відповідності ключів'):
        path = st.selectbox(
            'Група оголошень для налаштування', selected, format_func=' / '.join,
            key=f'campaign-criterion-group-{dataset_id}',
        )
        with st.form(f'campaign-group-criterion-{dataset_id}-{path!r}'):
            criterion = st.selectbox(
                'Criterion Type для групи', match_options,
                index=match_options.index(group_types.get(path, 'Exact')),
                help='Застосовується до всіх ключів вибраної групи та замінює їхні попередні типи.',
            )
            if st.form_submit_button('Застосувати до всіх ключів групи'):
                group_types[path] = criterion
                overrides.pop(path, None)
                revisions[path] = revisions.get(path, 0) + 1
                st.success(f'Для всіх ключів групи встановлено {criterion}.')

        rows = by_path.get_group(path)[['Keyword']].copy().reset_index(drop=True)
        rows['Criterion Type'] = criterion_types(path, rows['Keyword'])
        with st.form(f'campaign-criterion-{dataset_id}-{path!r}-{revisions.get(path, 0)}'):
            edited = st.data_editor(
                rows, hide_index=True, disabled=['Keyword'],
                column_config={
                    'Criterion Type': st.column_config.SelectboxColumn(
                        options=match_options, required=True,
                    ),
                },
            )
            if st.form_submit_button('Зберегти типи відповідності'):
                overrides[path] = dict(zip(edited['Keyword'], edited['Criterion Type']))
                st.success('Типи відповідності збережено.')

    for group, subgroup in selected:
        name = f'{group} / {subgroup}'
        included = by_path.get_group((group, subgroup)).sort_values(V, ascending=False)
        stats = candidates[candidates['Група'].eq(group) & candidates['Підгрупа'].eq(subgroup)].iloc[0]
        if included.empty:
            continue
        volume = included[V].sum()
        free = included.loc[included['Ціновий інтент'].eq('Free'), V].sum()
        rationale = f'Спільна тема «{group}», уточнення «{subgroup}».'
        if volume > 0 and free / volume >= .5:
            rationale += ' Переважає Free-інтент. Виділіть його в окремий тест.'
        elif len(included) == 1:
            rationale += ' У плані один ключ. Перевірте, чи достатньо попиту для окремої групи.'
        else:
            rationale += ' Перевірте, чи можна відповісти на ці запити одним оголошенням.'
        assigned_campaign = campaign_by_group[(group, subgroup)]
        keyword_rows = included[['Keyword', V]].assign(
            Кампанія=assigned_campaign, **{
                'Група оголошень': name,
                'Criterion Type': criterion_types((group, subgroup), included['Keyword']),
            },
        )
        keyword_rows['Назва SKAG'] = ''
        if (group, subgroup) in grouped_as_skag:
            keyword_rows = keyword_rows.loc[~keyword_rows['Keyword'].str.strip().str.casefold().duplicated()].copy()
            keyword_rows['Група оголошень'] = name + ' / ' + keyword_rows['Keyword']
            keyword_rows['Назва SKAG'] = keyword_rows['Keyword'] + ' (' + keyword_rows['Criterion Type'].str.lower() + ')'
            rationale = 'SKAG: окреме оголошення для одного ключового слова.'
        keyword_sets.append(keyword_rows)
        for ad_group, group_rows in keyword_rows.groupby('Група оголошень', sort=False):
            clusters[ad_group] = (stats['Інтент'], group, subgroup)
            planned_groups.append({
                'Кампанія': assigned_campaign,
                'Група оголошень': ad_group,
                'Ключі': len(group_rows),
                'Попит': group_rows[V].sum(),
                'Score підгрупи': stats['Score'],
                'Гіпотеза': rationale,
            })

    if not planned_groups:
        st.info('Додайте хоча б один ключ до плану.')
        return {}

    overview = pd.DataFrame(planned_groups)
    keywords = pd.concat(keyword_sets, ignore_index=True)[['Кампанія', 'Група оголошень', 'Keyword', 'Criterion Type', V, 'Назва SKAG']]
    labels = skag_labels(keywords)
    st.markdown('**Структура кампанії**')
    show_table(overview.assign(**{'Група оголошень': overview['Група оголошень'].replace(labels)}).round(2))
    st.markdown('**Ключові слова для запуску**')
    show_table(keywords.drop(columns='Назва SKAG').assign(**{
        'Група оголошень': keywords['Група оголошень'].replace(labels),
    }))
    return {'План кампанії': overview, 'Ключі кампанії': keywords, 'Сегменти': clusters}


def campaign_export_readiness(planned, targets, ad_sheets, rsa_count, headline_count, description_count):
    group_column = 'Група оголошень'
    key_counts = planned.groupby(group_column).size()
    headline_totals = ad_sheets['Заголовки'].groupby([group_column, 'RSA']).size()
    description_totals = ad_sheets['Описи'].groupby([group_column, 'RSA']).size()
    ready = set()
    rows = []
    for name, _, _ in targets:
        missing = []
        for variant in range(1, rsa_count + 1):
            pair = (name, variant)
            headlines_found = headline_totals.get(pair, 0)
            descriptions_found = description_totals.get(pair, 0)
            if headlines_found == headline_count and descriptions_found == description_count:
                ready.add(pair)
            else:
                missing.append(
                    f'RSA #{variant}: заголовки {headlines_found}/{headline_count}, '
                    f'описи {descriptions_found}/{description_count}'
                )
        complete = rsa_count - len(missing)
        rows.append({
            group_column: name,
            'Ключі': int(key_counts.get(name, 0)),
            'Готові RSA': f'{complete}/{rsa_count}',
            'До експорту': 'Так' if complete else 'Ні',
            'Чого бракує': '; '.join(missing) or '—',
        })
    return pd.DataFrame(rows), ready


def skag_labels(planned):
    if 'Назва SKAG' not in planned:
        return {}
    rows = planned.loc[planned['Назва SKAG'].ne(''), ['Група оголошень', 'Назва SKAG']]
    return dict(rows.itertuples(index=False, name=None))


def campaign_ad_group_names(groups):
    themes = {
        'Generic dating': 'GD', 'Mature dating': 'MD', 'Local dating': 'LD',
        'International dating': 'ID', 'Casual dating': 'CD', 'Free dating': 'FD',
        'Serious relationships': 'SR', 'Chat & flirt': 'Chat', 'LGBTQ+': 'LGBTQ',
        'Нішеві знайомства': 'Niche', 'CBrand Tinder': 'CBrand', 'Бренди: навігація': 'Brand', 'Бренди: альтернативи': 'BrandAlt',
    }
    subgroups = {
        'Сайти': 'Sites', 'Застосунки': 'Apps', 'Пошук людей': 'People',
        'Загальні запити': 'General', 'Поруч зі мною': 'Nearby', 'За віком': 'Age',
        'Альтернативи й порівняння': 'Alternatives',
    }
    names, used = {}, set()
    for group in sorted(set(groups)):
        theme, _, subgroup = group.partition(' / ')
        theme_words = re.findall(r'[A-Za-z0-9]+', theme)
        subgroup_words = re.findall(r'[A-Za-z0-9]+', subgroup)
        prefix = themes.get(theme) or ''.join(word[0].upper() for word in theme_words) or 'Group'
        suffix = subgroups.get(subgroup) or ''.join(word.title() for word in subgroup_words) or 'General'
        base = f'{prefix}_{suffix}'
        name = base
        number = 2
        while name.casefold() in used:
            name = f'{base}_{number}'
            number += 1
        names[group] = name
        used.add(name.casefold())
    return names


def campaign_export_sheets(planned, headlines_table, descriptions_table, destinations):
    headline_columns = [f'headline {number}' for number in range(1, 16)]
    description_columns = [f'Description {number}' for number in range(1, 5)]
    ad_columns = ['Campaign', 'Ad group', *headline_columns, *description_columns, 'Path 1', 'Path 2', 'Final URL']
    export_names = campaign_ad_group_names(planned['Група оголошень'])
    export_names.update(skag_labels(planned))
    exported_groups = set()
    ads = []
    for (group, variant), headlines_rows in headlines_table.groupby(['Група оголошень', 'RSA'], sort=False):
        if group not in destinations:
            continue
        descriptions_rows = descriptions_table.loc[
            descriptions_table['Група оголошень'].eq(group) & descriptions_table['RSA'].eq(variant)
        ]
        if descriptions_rows.empty:
            continue
        campaign = planned.loc[planned['Група оголошень'].eq(group), 'Кампанія'].iloc[0]
        ads.append({
            'Campaign': campaign, 'Ad group': export_names[group],
            **{f'headline {position}': text for position, text in zip(headlines_rows['Позиція'], headlines_rows['Headline'])},
            **{f'Description {position}': text for position, text in zip(descriptions_rows['Позиція'], descriptions_rows['Description'])},
            **destinations[group],
        })
        exported_groups.add(group)
    keywords = planned[planned['Група оголошень'].isin(exported_groups)]
    structure = keywords.rename(columns={'Кампанія': 'Campaign', 'Група оголошень': 'Ad group', 'Keyword': 'keyword'})
    structure['Ad group'] = structure['Ad group'].map(export_names)
    return {
        'Campaign structure': structure[['Campaign', 'Ad group', 'keyword', 'Criterion Type']],
        'Ads_for_adgroups': pd.DataFrame(ads, columns=ad_columns).dropna(axis=1, how='all'),
    }


def normalize_campaign_url(value):
    value = value.strip()
    if not value or any(char.isspace() or char == '\\' for char in value):
        return None

    has_protocol = '://' in value
    url = value if has_protocol else 'https://' + value.removeprefix('//')
    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
        _ = parsed.port  # Validate an explicitly supplied port.
    except ValueError:
        return None
    if (parsed.scheme not in ('http', 'https') or not hostname or parsed.username is not None
            or (not has_protocol and '.' not in hostname)):
        return None
    if not has_protocol and not parsed.path:
        return parsed._replace(path='/').geturl()
    return url


def campaign_filename(final_url):
    host = urlsplit(final_url).hostname or 'campaign'
    labels = host.rstrip('.').split('.')
    if len(labels) > 2 and len(labels[-1]) == 2 and labels[-2] in {'co', 'com', 'net', 'org', 'ac'}:
        domain = labels[-3]
    else:
        domain = labels[-2] if len(labels) > 1 else labels[0]
    label = 'DatingsMatch' if domain == 'datingsmatch' else ''.join(
        word.capitalize() for word in domain.split('-') if word.isascii() and word.isalnum()
    )
    return f'CAMPAIGN_STRUCTURE_{label or "Campaign"}.xlsx'


def generate_ai_rsa(client, model, keywords, rules, headline_count, description_count,
                    used_headlines, used_descriptions):
    headline_assets, description_assets = ai_rsa(
        client, model, keywords, rules, headline_count + 3, description_count + 2,
        used_headlines, used_descriptions,
    )

    def rank_assets():
        return (
            prioritize_headlines(
                headline_assets, keywords, headline_count, fill_remaining=True,
                preserve_order=True, excluded=used_headlines,
            ),
            prioritize_headlines(
                description_assets, keywords, description_count, priority_slots=2, fill_remaining=True,
                preserve_order=True, excluded=used_descriptions,
            ),
        )

    headlines_rows, descriptions_rows = rank_assets()
    for _ in range(2):
        missing_headlines = headline_count - len(headlines_rows)
        missing_descriptions = description_count - len(descriptions_rows)
        if not (missing_headlines or missing_descriptions):
            break
        try:
            extra_headlines, extra_descriptions = ai_rsa(
                client, model, keywords, rules,
                missing_headlines + 4 if missing_headlines else 0,
                missing_descriptions + 2 if missing_descriptions else 0,
                [*used_headlines, *headline_assets], [*used_descriptions, *description_assets],
            )
        except Exception:
            break
        headline_assets.extend(extra_headlines)
        description_assets.extend(extra_descriptions)
        headlines_rows, descriptions_rows = rank_assets()
    return headlines_rows, descriptions_rows


@st.cache_data(show_spinner=False)
def import_keywords(content, filename):
    source = BytesIO(content)
    source.name = filename
    data, months = load(source)
    if data.empty:
        raise ValueError('Файл не містить ключових слів.')
    return data.reset_index(drop=True), months


def show_rsa_loader(placeholder):
    placeholder.html("""
        <style>
            .dsl-rsa-loader {
                position: fixed; inset: 0; z-index: 1000; display: grid;
                place-items: center; background: rgba(12, 10, 20, .55);
                pointer-events: none;
            }
            .dsl-rsa-loader-card {
                display: grid; justify-items: center; gap: 14px; padding: 24px;
                color: #f7f3ff; background: #231e30; border-radius: 20px;
                box-shadow: 0 12px 50px rgba(0, 0, 0, .4);
            }
            .dsl-rsa-loader-circle {
                position: relative; width: 68px; height: 68px;
                display: grid; place-items: center;
            }
            .dsl-rsa-loader-circle::before {
                content: ""; position: absolute; inset: 0; border-radius: 50%;
                border: 3px solid #42365a; border-top-color: #b498ff;
                animation: dsl-rsa-spin 1s linear infinite;
            }
            .dsl-rsa-loader-icon {
                position: absolute; font-size: 23px; line-height: 1;
                opacity: 0; animation: dsl-rsa-icon 3.6s linear infinite;
            }
            .dsl-rsa-loader-icon:nth-child(2) { animation-delay: 1.2s; }
            .dsl-rsa-loader-icon:nth-child(3) { animation-delay: 2.4s; }
            .dsl-rsa-ads-mark { width: 32px; height: 30px; }
            .dsl-rsa-ads-mark i { position: absolute; display: block; border-radius: 8px; }
            .dsl-rsa-ads-mark i:nth-child(1) {
                width: 10px; height: 28px; left: 5px; top: 1px;
                background: #fbbc04; transform: rotate(30deg);
            }
            .dsl-rsa-ads-mark i:nth-child(2) {
                width: 10px; height: 28px; right: 5px; top: 1px;
                background: #4285f4; transform: rotate(-30deg);
            }
            .dsl-rsa-ads-mark i:nth-child(3) {
                width: 10px; height: 10px; left: 1px; bottom: 1px; background: #34a853;
            }
            @keyframes dsl-rsa-spin { to { transform: rotate(360deg); } }
            @keyframes dsl-rsa-icon {
                0%, 30% { opacity: 1; }
                33.333%, 100% { opacity: 0; }
            }
            @media (prefers-reduced-motion: reduce) {
                .dsl-rsa-loader-circle::before, .dsl-rsa-loader-icon { animation: none; }
                .dsl-rsa-loader-icon:first-child { opacity: 1; }
            }
        </style>
        <div class="dsl-rsa-loader" role="status">
            <div class="dsl-rsa-loader-card">
                <div class="dsl-rsa-loader-circle" aria-hidden="true">
                    <span class="dsl-rsa-loader-icon dsl-rsa-ads-mark"><i></i><i></i><i></i></span>
                    <span class="dsl-rsa-loader-icon">🔑</span>
                    <span class="dsl-rsa-loader-icon">📄</span>
                </div>
                <span>Генеруємо оголошення…</span>
            </div>
        </div>
    """)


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


GOOGLE_EXPORT_REDIRECT = 'https://dating-semantic-lab.streamlit.app/'
GOOGLE_EXPORT_SCOPE = 'https://www.googleapis.com/auth/drive.file'
GOOGLE_EXPORT_TTL = 600


@st.cache_resource
def pending_google_exports():
    return {}, Lock()


def google_export_config():
    try:
        top_level = st.secrets
        google_settings = top_level.get('google_export', {})
    except FileNotFoundError:
        top_level = google_settings = {}

    def get_setting(key):
        value = top_level.get(key) or google_settings.get(key) or os.getenv(key)
        return value.strip() if isinstance(value, str) else None

    return get_setting('GOOGLE_EXPORT_CLIENT_ID'), get_setting('GOOGLE_EXPORT_CLIENT_SECRET')


def google_export_authorization(filename, content, client_id):
    state = 'dsl-sheets-' + token_urlsafe(32)
    verifier = token_urlsafe(48)
    challenge = b64encode(sha256(verifier.encode()).digest(), altchars=b'-_').decode().rstrip('=')
    pending, lock = pending_google_exports()
    now = monotonic()
    with lock:
        for expired in [key for key, item in pending.items() if item[0] <= now]:
            del pending[expired]
        if sum(len(item[3]) for item in pending.values()) + len(content) > 24 * 1024 * 1024:
            raise ValueError('Зараз забагато активних експортів. Спробуйте за кілька хвилин.')
        pending[state] = (now + GOOGLE_EXPORT_TTL, verifier, filename, content)
    query = urlencode({
        'client_id': client_id, 'redirect_uri': GOOGLE_EXPORT_REDIRECT, 'response_type': 'code',
        'scope': GOOGLE_EXPORT_SCOPE, 'state': state, 'code_challenge': challenge,
        'code_challenge_method': 'S256', 'prompt': 'select_account',
    })
    return 'https://accounts.google.com/o/oauth2/v2/auth?' + query


def create_google_sheet(code, verifier, filename, content, client_id, client_secret):
    token_request = Request(
        'https://oauth2.googleapis.com/token',
        data=urlencode({
            'client_id': client_id, 'client_secret': client_secret, 'code': code,
            'code_verifier': verifier, 'redirect_uri': GOOGLE_EXPORT_REDIRECT,
            'grant_type': 'authorization_code',
        }).encode(),
        headers={'Content-Type': 'application/x-www-form-urlencoded'},
    )
    with urlopen(token_request, timeout=20) as response:
        access_token = json.load(response)['access_token']

    boundary = token_urlsafe(24)
    metadata = json.dumps({
        'name': filename.removesuffix('.xlsx'),
        'mimeType': 'application/vnd.google-apps.spreadsheet',
    })
    body = (
        f'--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n{metadata}\r\n'
        f'--{boundary}\r\nContent-Type: application/vnd.openxmlformats-officedocument.spreadsheetml.sheet\r\n\r\n'
    ).encode() + content + f'\r\n--{boundary}--\r\n'.encode()
    request = Request(
        'https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields=id',
        data=body,
        headers={'Authorization': f'Bearer {access_token}', 'Content-Type': f'multipart/related; boundary={boundary}'},
    )
    with urlopen(request, timeout=30) as response:
        sheet_id = json.load(response)['id']
    return f'https://docs.google.com/spreadsheets/d/{sheet_id}/edit'


def show_google_export_result(state):
    st.subheader('Експорт у Google Sheets')
    pending, lock = pending_google_exports()
    with lock:
        item = pending.get(state)
    if st.query_params.get('error'):
        with lock:
            pending.pop(state, None)
        st.info('Авторизацію Google скасовано.')
    elif not item or item[0] <= monotonic():
        st.warning('Посилання для експорту прострочене або вже використане.')
    elif st.query_params.get('code'):
        st.write(f'Створити таблицю «{item[2].removesuffix(".xlsx")}» в обраному Google Drive?')
        if st.button('Створити таблицю', type='primary'):
            with lock:
                item = pending.pop(state, None)
            if not item or item[0] <= monotonic():
                st.warning('Посилання для експорту прострочене або вже використане.')
            else:
                try:
                    with st.spinner('Створюємо таблицю…'):
                        link = create_google_sheet(st.query_params['code'], *item[1:], *google_export_config())
                    st.link_button('Відкрити в Google Sheets', link, type='primary')
                except (URLError, TimeoutError, ValueError, KeyError):
                    st.error('Не вдалося створити таблицю. Почніть експорт знову або завантажте Excel.')
    st.link_button('Повернутися до застосунку', GOOGLE_EXPORT_REDIRECT)
    st.stop()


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

google_export_state = st.query_params.get('state', '')
if google_export_state.startswith('dsl-sheets-'):
    show_google_export_result(google_export_state)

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
    const activityKey = storageKey + ":last-active";
    const idleLimit = 12 * 60 * 60 * 1000;
    const activityInterval = 60 * 1000;

    function removeFile() {
        localStorage.removeItem(storageKey);
        localStorage.removeItem(activityKey);
    }

    function recordActivity(event) {
        if (!event.isTrusted) return;
        try {
            const lastActive = Number(localStorage.getItem(activityKey));
            const now = Date.now();
            if (lastActive > 0 && now - lastActive >= activityInterval && now - lastActive < idleLimit) {
                localStorage.setItem(activityKey, String(now));
            }
        } catch {
            // The current session remains usable when browser storage is unavailable.
        }
    }

    try {
        if (data.clear) {
            removeFile();
            setStateValue("restore", { file: null });
        } else if (data.file) {
            localStorage.setItem(storageKey, JSON.stringify(data.file));
            localStorage.setItem(activityKey, String(Date.now()));
            setStateValue("restore", { file: data.file });
        } else if (!data.initialized) {
            const saved = localStorage.getItem(storageKey);
            const lastActive = Number(localStorage.getItem(activityKey));
            const now = Date.now();
            const valid = saved && lastActive > 0 && lastActive <= now && now - lastActive < idleLimit;
            if (valid) {
                localStorage.setItem(activityKey, String(now));
                setStateValue("restore", { file: JSON.parse(saved) });
            } else {
                removeFile();
                setStateValue("restore", { file: null, expired: Boolean(saved) });
            }
        }
    } catch {
        setStateValue("restore", { file: null, unavailable: true });
    }

    const events = ["pointerdown", "keydown", "wheel"];
    for (const event of events) window.addEventListener(event, recordActivity, { capture: true, passive: true });
    return () => {
        for (const event of events) window.removeEventListener(event, recordActivity, true);
    };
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
    st.session_state.pop('ai_rsa_job', None)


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
        original[[*HIERARCHY, 'Ціновий інтент']] = pd.DataFrame(
            original.Keyword.map(segment).tolist(), index=original.index,
        )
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
elif source is None and stored and stored.get('expired'):
    st.caption('Термін зберігання файлу минув. Завантажте файл знову.')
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
def save_group_editor(editor_key, edits_key, exclusion_key, keywords, editable):
    rows = st.session_state[editor_key]['edited_rows']
    assignments = st.session_state.setdefault(edits_key, {})
    negatives = st.session_state.setdefault(exclusion_key, set())
    for index, row in rows.items():
        changes = {label: row[label] for label in editable if label in row}
        if changes:
            assignments.setdefault(index, {}).update(changes)
        if 'До мінус-слів' in row:
            if row['До мінус-слів']:
                negatives.add(keywords[index])
            else:
                negatives.discard(keywords[index])


exclusion_key = f'demand-negative-keywords-{dataset_id}'
manual_negatives = st.session_state.get(exclusion_key, set())

with editing:
    st.caption('Зміни діють у поточній сесії. Прапорець «До мінус-слів» виключає ключ з аналітики й плану кампанії.')
    editable = [*HIERARCHY, 'Ціновий інтент']
    edits_key = f'group-edits-{dataset_id}'
    original_columns = original[['Keyword', *editable]].copy()
    saved_edits = st.session_state.get(edits_key, {})
    for position, changes in saved_edits.items():
        for label, value in changes.items():
            original_columns.at[position, label] = value
    editor_revision = sha256(repr(sorted(manual_negatives)).encode()).hexdigest()
    editor_key = f'group-editor-{dataset_id}-{editor_revision}'
    assignments = st.data_editor(
        original_columns.assign(**{'До мінус-слів': original['Keyword'].isin(manual_negatives)}),
        disabled=['Keyword'], hide_index=True, key=editor_key,
        column_order=['Keyword', 'До мінус-слів', *editable],
        on_change=save_group_editor,
        args=(editor_key, edits_key, exclusion_key, tuple(original['Keyword']), editable),
        column_config={
            **column_help(['Keyword', *editable]),
            'До мінус-слів': st.column_config.CheckboxColumn(
                help='Позначте для ручного виключення або зніміть позначку, щоб його скасувати.',
            ),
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

auto_excluded = data['Інтент'].eq('На перевірку або виключення')
manual_excluded = data['Keyword'].isin(manual_negatives)
excluded = auto_excluded | manual_excluded
negative_words = data.loc[excluded, ['Keyword', 'Група']].rename(columns={'Група': 'Причина виключення'})
negative_words.loc[manual_excluded & ~auto_excluded, 'Причина виключення'] = 'Виключено вручну'
negative_words = negative_words.sort_values(['Причина виключення', 'Keyword'], ignore_index=True)
data = data.loc[~excluded]

def restore_manual_negatives(exclusion_key, selection_key):
    st.session_state[exclusion_key].difference_update(st.session_state.pop(selection_key, ()))


with negatives_tab:
    st.caption(f'Виключено з аналізу: {len(negative_words)} запитів.')
    restorable = negative_words.loc[
        negative_words['Причина виключення'].eq('Виключено вручну'), 'Keyword',
    ].drop_duplicates()
    if not restorable.empty:
        selection_key = f'{exclusion_key}-restore'
        selected_for_restore = st.multiselect(
            'Ключові слова для повернення до аналізу',
            sorted(restorable, key=str.casefold), key=selection_key,
            placeholder='Оберіть виключені вручну ключові слова',
        )
        st.button(
            'Повернути до аналізу', disabled=not selected_for_restore,
            on_click=restore_manual_negatives, args=(exclusion_key, selection_key),
        )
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
    show_footer()
    st.stop()

with overview:
    grouping_labels = {1: 'Інтент', 2: 'Тема', 3: 'Група оголошень'}
    depth = st.radio(
        'Рівень групування', [1, 2, 3], index=0, horizontal=True,
        key=f'overview-grouping-{dataset_id}',
        format_func=grouping_labels.__getitem__,
    )
    summary = summarize(data, months, depth, weights, coverage)
    show_table(summary.round(2))
    card_depth = max(2, depth)
    card_summary = summary if card_depth == depth else summarize(data, months, card_depth, weights, coverage)
    show_group_card(data, card_summary, HIERARCHY[:card_depth], weights, coverage, exclusion_key)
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
        'Джерело ключів', ['Групи з плану кампанії', 'Семантична підгрупа'] if has_plan
        else ['Семантична підгрупа'], horizontal=True,
    )
    targets = []
    labels = {}
    if source_type == 'Групи з плану кампанії':
        names = planned['Група оголошень'].unique().tolist()
        labels = skag_labels(planned)
        selected_groups = st.multiselect(
            'Групи оголошень для генерації', names, default=names[:1],
            format_func=lambda name: labels.get(name, name),
        )
        for name in selected_groups:
            words = planned.loc[planned['Група оголошень'].eq(name), 'Keyword']
            cluster = plan_sheets['Сегменти'][name]
            targets.append((name, cluster, tuple(words)))
    else:
        options = list(data[HIERARCHY].drop_duplicates().itertuples(index=False, name=None))
        cluster = st.selectbox('Семантична підгрупа', options, format_func=' / '.join)
        mask = data[HIERARCHY].eq(pd.Series(cluster, index=HIERARCHY)).all(axis=1)
        selected_data = data.loc[mask].sort_values(V, ascending=False)
        targets.append(('', cluster, tuple(selected_data['Keyword'])))

    mode = st.radio('Режим', ['Шаблони', 'AI'], horizontal=True)
    is_ai = mode == 'AI'
    if is_ai:
        rules = st.text_area(
            'Власні інструкції для заголовків і описів',
            height=150,
            max_chars=1500,
            placeholder='Наприклад: спокійний тон, без знаків оклику. У першому RSA зроби акцент на знайомствах поруч, у другому — на спілкуванні.',
            help='Напишіть побажання звичайним текстом. Вони застосовуються до всіх вибраних груп.',
            key='rules-AI',
        )
    else:
        rules = 'avoid: free, guaranteed\nmax: 30'
        with st.expander('Правила шаблонів'):
            st.markdown(
                '- Англійська мова. До 30 символів у заголовку та до 90 в описі.\n'
                '- Без слів `free`, `guaranteed` і формулювань про флірт чи сексуальні послуги.\n'
                '- Рекламуємо сайт знайомств. Без згадок про застосунки, завантаження, '
                'встановлення та магазини застосунків.\n'
                '- Входження ключів має пріоритет у заголовках 1–4 та описах 1–2.\n'
                '- Заголовки 5–7: мотиви. 8–10: сценарії. 11–13: заклики до дії. '
                '14: перевага сайту. 15: додатковий сценарій.\n'
                '- Опис 3: як почати. Опис 4: інший мотив і заклик до дії.\n'
                '- Без відомих назв конкурентів і близьких повторів.'
            )
    model = os.getenv('HEADLINES_MODEL') or 'gpt-4.1-mini'
    api_key = os.getenv('OPENAI_API_KEY')
    base_url = os.getenv('HEADLINES_API_BASE_URL')
    for credential_key in ('session-openai-api-key', 'openai-session-credential', 'openai-credential-entry'):
        st.session_state.pop(credential_key, None)
    if is_ai:
        if api_key:
            st.caption('Одна генерація обробляє всі вибрані групи.')
        else:
            st.info('AI-генерація стане доступною після налаштування ключа на сервері.')
    if not targets:
        st.info('Оберіть хоча б одну групу оголошень.')
    st.markdown('**Кількість оголошень і текстів**')
    rsa_column, headline_column, description_column = st.columns(3)
    rsa_count = rsa_column.number_input('RSA на групу', min_value=1, max_value=2, value=2)
    headline_count = headline_column.number_input('Заголовків на RSA', min_value=3, max_value=15, value=15)
    description_count = description_column.number_input('Описів на RSA', min_value=2, max_value=4, value=4)
    output_context = (dataset_id, tuple(targets), mode, rules, rsa_count, headline_count, description_count)
    saved = st.session_state.get('headlines_result')
    previous = saved[1] if saved and saved[0] == output_context else []
    completed_jobs = {
        (name, cluster, variant)
        for name, cluster, variants in previous
        for variant, rows, descriptions_rows, error in variants
        if not error and len(rows) == headline_count and len(descriptions_rows) == description_count
    }
    completed = len(completed_jobs)
    total = len(targets) * rsa_count
    batch_size = 5
    job = st.session_state.get('ai_rsa_job')
    if job and (job[0] != output_context or not is_ai or not api_key):
        st.session_state.pop('ai_rsa_job', None)
        job = None
    continuing = is_ai and bool(previous) and completed < total
    clicked = st.button(
        'Продовжити генерацію' if continuing else 'Згенерувати',
        disabled=bool(job) or not targets or (is_ai and not api_key) or (is_ai and completed == total),
    )
    if clicked and is_ai:
        pending = {(name, cluster, variant) for name, cluster, _ in targets
                   for variant in range(1, rsa_count + 1)} - completed_jobs
        job = (output_context, pending)
        st.session_state['ai_rsa_job'] = job
    generate = clicked or bool(job)
    if generate:
        loader = st.empty()
        progress = st.progress(0, text='Підготовка до генерації…') if is_ai else None
        if not is_ai:
            show_rsa_loader(loader)
        try:
            results = {
                (name, cluster): {variant[0]: variant for variant in variants}
                for name, cluster, variants in previous
            } if is_ai else {}
            attempted = 0
            if is_ai:
                from openai import OpenAI
                client = OpenAI(api_key=api_key, base_url=base_url, timeout=30, max_retries=0)
            for name, cluster, keywords in targets:
                variants = results.setdefault((name, cluster), {})
                for variant in range(1, rsa_count + 1):
                    item = (name, cluster, variant)
                    if job and item not in job[1]:
                        continue
                    old = variants.get(variant)
                    if is_ai and attempted >= batch_size:
                        break
                    attempted += 1
                    other_ads = [item for position, item in variants.items() if position != variant]
                    used_headlines = [row[1] for item in other_ads for row in item[1]]
                    used_descriptions = [row[1] for item in other_ads for row in item[2]]
                    if progress is not None:
                        progress.progress(
                            completed / total,
                            text=f'Готово {completed}/{total} · {labels.get(name, name) or " / ".join(cluster)} · RSA #{variant}',
                        )
                    try:
                        competitor = cluster[0] == 'Конкуренти'
                        if cluster[1] in EXCLUDE or (cluster[0] != 'Пошук знайомств' and not (competitor and name)):
                            raise ValueError('Група потребує ручної перевірки перед генерацією.')
                        copy_theme = 'Generic dating' if competitor else cluster[1]
                        if is_ai:
                            rows, description_rows = generate_ai_rsa(
                                client, model, keywords, rules, headline_count, description_count,
                                used_headlines, used_descriptions,
                            )
                        else:
                            rows = headlines(
                                copy_theme, keywords, rules, prioritize_keywords=True, rsa=True,
                                excluded=used_headlines, rsa_count=headline_count,
                            )
                            description_rows = descriptions(
                                copy_theme, keywords, rules, excluded=used_descriptions, count=description_count,
                            )
                        current = (variant, rows, description_rows, '')
                    except ValueError as error:
                        current = (variant, [], [], str(error))
                    except Exception as error:
                        status = getattr(error, 'status_code', None)
                        code = getattr(error, 'code', None)
                        message = {
                            400: 'OpenAI відхилив параметри запиту.',
                            401: 'OpenAI не прийняв серверний API-ключ.',
                            403: 'OpenAI відхилив доступ до моделі або проєкту.',
                            404: 'OpenAI не знайшов налаштовану модель або адресу API.',
                            429: 'OpenAI тимчасово обмежив частоту запитів.',
                        }.get(status, 'Не вдалося отримати результат від AI-провайдера.')
                        if code == 'insufficient_quota':
                            message = 'OpenAI повідомив, що у проєкті недостатньо доступної квоти. Перевірте Billing на OpenAI Platform.'
                        elif status in (400, 401, 403, 404, 429):
                            message += f' (HTTP {status})'
                        current = (variant, [], [], message)
                    if old and (old[1] or old[2]) and current[3]:
                        current = old
                    variants[variant] = current
                    st.session_state['headlines_result'] = (
                        output_context,
                        [(key[0], key[1], [items[i] for i in sorted(items)])
                         for key, items in results.items() if items],
                    )
                    if job:
                        job[1].discard(item)
                    if not current[3] and len(current[1]) == headline_count and len(current[2]) == description_count:
                        completed += 1
                if is_ai and attempted >= batch_size:
                    break
        finally:
            loader.empty()
        if progress is not None:
            progress.progress(completed / total, text=f'Готово {completed}/{total} RSA')
            if job[1]:
                st.rerun()
            st.session_state.pop('ai_rsa_job', None)
            st.rerun()

    if is_ai and previous and not generate:
        st.caption(f'Готово {completed}/{total} RSA.')
        if completed < total:
            st.info('Неповні RSA можна повторно обробити кнопкою «Продовжити генерацію».')

    export_rows = {'Headline': [], 'Description': []}
    saved = st.session_state.get('headlines_result')
    if saved and saved[0] == output_context:
        if any(name in labels for name, _, _ in saved[1]):
            st.caption('Тексти RSA для SKAG доступні у файлі експорту.')
        for name, cluster, variants in saved[1]:
            preview = name not in labels
            if preview:
                st.subheader(name or ' / '.join(cluster))
                columns = st.columns(rsa_count)
            metadata = {'Група оголошень': name, **dict(zip(HIERARCHY, cluster))}
            for variant, rows, description_rows, error in variants:
                if preview:
                    with columns[variant - 1]:
                        st.markdown(f'### RSA #{variant}')
                        if error:
                            st.warning(error)
                if error:
                    continue
                for asset, label, assets, expected in (
                    ('Headline', 'Заголовки', rows, headline_count),
                    ('Description', 'Описи', description_rows, description_count),
                ):
                    records = [
                        {'Позиція': position, asset: copy, 'Символів': len(copy),
                         'RSA': variant, **metadata}
                        for position, copy, *_ in assets
                    ]
                    export_rows[asset].extend(records)
                    if preview:
                        with columns[variant - 1]:
                            st.markdown(f'**{label} ({len(assets)}/{expected})**')
                            table = pd.DataFrame(records, columns=['Позиція', asset, 'Символів'])
                            st.dataframe(
                                table, height='content', hide_index=True,
                                column_config=column_help(table.columns),
                            )

    ad_sheets = {
        sheet: pd.DataFrame(
            export_rows[asset], columns=['Позиція', asset, 'Символів', 'RSA', 'Група оголошень', *HIERARCHY],
        )
        for asset, sheet in [('Headline', 'Заголовки'), ('Description', 'Описи')]
    }
    st.subheader('Експорт структури й оголошень')
    if source_type != 'Групи з плану кампанії':
        st.info('Додайте групу у вкладці «План кампанії», потім оберіть «Групи з плану кампанії» і згенеруйте RSA.')
    elif not targets:
        st.info('Оберіть групи оголошень для експорту.')
    export_groups = []
    if source_type == 'Групи з плану кампанії' and targets:
        readiness, ready_pairs = campaign_export_readiness(
            planned, targets, ad_sheets, rsa_count, headline_count, description_count,
        )
        show_table(readiness.assign(**{'Група оголошень': readiness['Група оголошень'].replace(labels)}))
        ready_names = {name for name, _ in ready_pairs}
        export_groups = [name for name, _, _ in targets if name in ready_names]
        if not export_groups:
            st.info('Для експорту потрібен хоча б один RSA з усіма заданими заголовками й описами.')
        elif len(ready_pairs) < len(targets) * rsa_count:
            st.warning(
                f'До експорту готові {len(export_groups)} з {len(targets)} груп, '
                f'RSA: {len(ready_pairs)} з {len(targets) * rsa_count}. '
                'Неповні RSA пропущено.'
            )

    if export_groups:
        export_assets = {
            name: table.loc[pd.MultiIndex.from_frame(table[['Група оголошень', 'RSA']]).isin(ready_pairs)]
            for name, table in ad_sheets.items()
        }
        common_url = st.text_input(
            'Final URL для всіх груп', placeholder='example.com', key=f'campaign-final-url-{dataset_id}',
        ).strip()
        path_1_column, path_2_column = st.columns(2)
        common_path_1 = path_1_column.text_input(
            'Path 1 для всіх груп', placeholder='dating', max_chars=15, key=f'campaign-path-1-{dataset_id}',
        ).strip() or 'dating'
        common_path_2 = path_2_column.text_input(
            'Path 2 для всіх груп', placeholder='chat', max_chars=15, key=f'campaign-path-2-{dataset_id}',
        ).strip() or 'chat'
        group_set_id = sha256(repr(export_groups).encode()).hexdigest()
        landing_pages = st.data_editor(
            pd.DataFrame({
                'Ad group': [labels.get(group, group) for group in export_groups], 'Final URL': [''] * len(export_groups),
                'Path 1': [''] * len(export_groups), 'Path 2': [''] * len(export_groups),
            }),
            hide_index=True, disabled=['Ad group'],
            key=f'campaign-destinations-{dataset_id}-{group_set_id}',
            column_config={
                'Final URL': st.column_config.TextColumn(help='Залиште порожнім, щоб використати спільну адресу.'),
                'Path 1': st.column_config.TextColumn(max_chars=15),
                'Path 2': st.column_config.TextColumn(max_chars=15),
            },
        )
        destinations = {}
        for group, row in zip(export_groups, landing_pages.fillna('').to_dict('records')):
            url = normalize_campaign_url(row['Final URL'].strip() or common_url)
            if url:
                destinations[group] = {
                    'Final URL': url,
                    'Path 1': row['Path 1'].strip() or common_path_1,
                    'Path 2': row['Path 2'].strip() or common_path_2,
                }
        if len(destinations) < len(export_groups):
            st.info('Щоб завантажити Excel або відкрити Google Sheets, вкажіть спільну Final URL або адресу для кожної групи. Можна ввести домен, наприклад example.com, або повну адресу.')
        else:
            launch_sheets = campaign_export_sheets(planned, export_assets['Заголовки'], export_assets['Описи'], destinations)
            first_url = next(iter(destinations.values()))['Final URL']
            filename = campaign_filename(first_url)
            content = workbook(launch_sheets)
            excel_export, google_export = st.columns(2)
            excel_export.download_button(
                f'Завантажити {filename}', content, filename,
                mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                type='primary',
            )
            client_id, client_secret = google_export_config()
            with google_export:
                if not (client_id and client_secret):
                    st.caption('Експорт у Google Sheets стане доступним після підключення облікових даних Google OAuth.')
                if st.button('Експорт у Google Sheets', type='primary', disabled=not (client_id and client_secret)) and client_id and client_secret:
                    try:
                        link = google_export_authorization(filename, content, client_id)
                        st.link_button('Продовжити з Google', link, type='primary')
                    except ValueError as error:
                        st.warning(str(error))

show_footer()
