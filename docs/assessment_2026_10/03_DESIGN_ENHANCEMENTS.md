# 16 design enhancements with implementation sketches

Source-based UI assessment; rendered desktop/mobile testing remains outstanding. Examples use native Streamlit primitives and official documentation ([S11](06_RESEARCH_AND_INSPIRATION.md#s11--streamlit)). They are integration sketches, not a new application. UI snippets assume an imported `streamlit as st` and the explicitly described view-model inputs. Check installed version support, especially navigation, fragments and selectable tables. Do not run two navigation systems together; migrating to `st.navigation` replaces automatic `pages/` routing.

## D01 — Four clear journeys: Research, Live, Compare, Track

**Priority: P1 · Effort: M · Integration: replace the giant entry-page flow.** Consolidate overlapping intelligence tabs and pages. The entry point should configure the app, load event context and dispatch to focused pages; preserve the shared footer.

```python
import streamlit as st

# Proposed new entry point; proposed paths need to be created in implementation.
st.set_page_config(page_title='Fairway Oracle', page_icon='⛳', layout='wide')
page = st.navigation({
    'Tournament': [st.Page('views/research.py', title='Research', default=True),
                   st.Page('views/live.py', title='Live')],
    'Your workspace': [st.Page('views/compare.py', title='Compare'),
                       st.Page('views/track.py', title='Track')]
})
page.run()
```

**Acceptance:** a new visitor finds the selected event and research table immediately; each journey has one obvious purpose; footer and shared event state work on every page. Dependency: B07/F01.

## D02 — Persistent event and evidence ribbon

**Priority: P0 · Effort: S · Integration: top of each event page.** Make active event, forecast cutoff, roster state and offer freshness visible before any edge. This prevents a historical result or cached price from looking current.

```python
import streamlit as st

def event_ribbon(event, run):
    st.title(event['name'])
    st.caption(f"{event['course_name']} · {event['start_date']} · {event['format']}")
    a, b, c = st.columns(3)
    a.metric('Confirmed entrants', event['active_count'])
    b.metric('Forecast status', run['status'])
    c.metric('Offers captured', run['odds_time_label'])
    st.caption(f"Forecast evidence cutoff: {run['cutoff_label']} · Run {run['id']}")
```

**Acceptance:** missing/stale/inferred states appear visibly; timestamp format includes timezone. Inputs come from B03 metadata, not local file modification time.

## D03 — Demand-loaded advanced analysis

**Priority: P1 · Effort: S · Integration: evaluation and backtest panels.** Put useful research first. A closed expander alone does not defer computation; require an explicit action and reuse a saved report.

```python
import streamlit as st
import pandas as pd

@st.cache_data(ttl=3600)
def read_evaluation(report_path, artifact_hash):
    return pd.read_json(report_path)

def evaluation_panel(report_path, artifact_hash):
    with st.expander('Model evaluation and methods'):
        if st.button('Load evaluation', key='load_eval'):
            st.session_state['show_eval'] = True
        if st.session_state.get('show_eval'):
            st.dataframe(read_evaluation(report_path, artifact_hash),
                         hide_index=True, width='stretch')
```

**Acceptance:** no fitting/evaluation executes while the panel is unopened; artifact hash invalidates cache; switching events does not display the wrong report. Dependency: B07/M16.

## D04 — Compact mobile research mode

**Priority: P1 · Effort: M · Integration: prediction table alternatives.** Offer a compact card view with one decision per card and no horizontal scrolling. A user-selectable compact mode works without fragile browser-width hacks. S17 accessibility inspiration.

```python
import streamlit as st

def compact_cards(rows):
    for row in rows[:8]:
        with st.container(border=True):
            st.subheader(row['name'])
            st.write(f"Win chance: {row['win_probability']:.1%}")
            st.write(f"Best offer: {row['decimal_odds']:.2f} · {row['book']}")
            st.caption(row['evidence_label'])
            st.button('Compare player', key=f"compare_{row['player_id']}")
```

**Acceptance:** test 375px and 768px viewports; tap targets, keyboard access and long names; do not duplicate large desktop tables below cards. Wire the button to shared compare state (D12).

## D05 — Numeric tables with purposeful columns

**Priority: P1 · Effort: S · Integration: main research table.** Keep probabilities numeric while displaying percentages. Sort on real values; distinguish probability, break-even price and offer-based EV. S03.

```python
import streamlit as st

def research_table(view):
    # view uses win_pct on a 0–100 scale; raw forecast uses 0–1.
    return st.dataframe(view, hide_index=True, width='stretch',
        column_order=['name', 'win_pct', 'fair_decimal', 'best_decimal',
                      'ev_per_unit', 'status'],
        column_config={
            'win_pct': st.column_config.NumberColumn('Win chance', format='%.1f%%'),
            'fair_decimal': st.column_config.NumberColumn('Fair price', format='%.2f'),
            'ev_per_unit': st.column_config.NumberColumn('EV / unit', format='%.3f')})
```

**Acceptance:** .09 outranks .08 numerically; missing prices remain blank; help text defines EV and full-field assumptions. Dependency: F02/B03.

## D06 — Evidence cards instead of misleading confidence

**Priority: P0 · Effort: S · Integration: “Model Confidence” section.** Separate player-specific explanations, uncertainty and validation. Global feature gain can remain in Methods, labelled appropriately.

```python
import streamlit as st

def evidence_card(card):
    with st.container(border=True):
        st.subheader('Evidence behind this forecast')
        st.write(card['main_driver'])
        st.caption(f"Measured rounds: {card['rounds']} · {card['freshness']}")
        st.write(f"Forecast range: {card['interval_label']}")
        st.caption(f"Validation: {card['validation_label']}")
        st.caption('Drivers describe the model; they do not prove cause.')
```

**Acceptance:** no feature-importance percentage presented as probability confidence; no interval without a documented method. Dependency: M15/F04.

## D07 — Explicit missing, stale and synthetic states

**Priority: P0 · Effort: S · Integration: weather, prices, live, empty states.** Make missing evidence visible and give the user a useful next action. Never silently replace unavailable observations with plausible-looking constants.

```python
import streamlit as st

def evidence_state(kind, message):
    render = {'verified': st.success, 'stale': st.warning,
              'missing': st.info, 'synthetic': st.warning,
              'invalid': st.error}
    if kind not in render:
        raise ValueError('Unknown evidence state')
    render[kind](f'{kind.upper()}: {message}')
```

**Acceptance:** synthetic weather is labelled before charts; unknown location never becomes Augusta; invalid prices disable price decisions without hiding other research. Dependency: B01.

## D08 — Form microcharts with sample sizes

**Priority: P1 · Effort: S · Integration: player cards.** Pair last-eight-round sparklines with a stable axis and actual counts. Give context without adding another screen-sized table. S03.

```python
import streamlit as st

def form_strip(history):
    history = history.sort_values('round_start').tail(8)
    st.caption(f'Recent measured rounds: {history.sg_total.notna().sum()}')
    st.line_chart(history.set_index('round_start')[['sg_total']],
                  height=160, width='stretch')
    st.caption('Strokes gained per round; positive is better.')
```

**Acceptance:** missing rounds appear as missing, not zero; player comparisons use identical scales and cutoff; current event data excluded from pre-event views. Dependency: F05/M02.

## D09 — Charts that explain their denominator

**Priority: P1 · Effort: S · Integration: calibration and probability charts.** Add axis units, baseline, sample count and interval method. Avoid ECE “<.1 is good” guidance when wins occur around 1%.

```python
import plotly.express as px

def reliability_chart(bins):
    # Values in [0,1]; error values are tournament-bootstrap distances.
    fig = px.scatter(bins, x='predicted', y='observed', size='events',
                     error_y='error_plus', error_y_minus='error_minus',
                     hover_data=['events', 'selections'])
    fig.add_shape(type='line', x0=0, y0=0, x1=1, y1=1,
                  line=dict(dash='dash', color='#637083'))
    fig.update_layout(xaxis_title='Forecast probability',
                      yaxis_title='Observed frequency')
    fig.update_xaxes(tickformat='.0%'); fig.update_yaxes(tickformat='.0%')
    return fig
```

**Acceptance:** sparse bins identified; tournament counts shown alongside row counts; a zero-predictor benchmark is included for rare events. Dependency: M15; S02/S15/S17.

## D10 — Accessible status language

**Priority: P1 · Effort: S · Integration: odds and recommendation labels.** Pair words/icons with colors and visible widget labels; retain keyboard order. S17.

```python
def decision_label(evidence_ok, ev):
    if not evidence_ok:
        return '⏸ Unavailable — evidence incomplete'
    if ev is None:
        return '○ Research only — no verified offer'
    if ev > 0:
        return '＋ Positive estimated EV — inspect evidence'
    return '− No positive estimated EV at this offer'
```

**Acceptance:** meaning survives grayscale; screen-reader and keyboard checks in rendered UI; sufficient contrast in both themes. Positive EV is not a “safe bet.” Dependency: F02/D07.

## D11 — Restrained golf-inspired visual tokens

**Priority: P1 · Effort: S · Integration: proposed `.streamlit/config.toml`.** Use fairway green sparingly, neutral surfaces and one consistent typography system. Review dark/light contrast in the rendered app; avoid internal `data-testid` selector dependencies. S11/S17.

```toml
[theme]
base = "light"
primaryColor = "#176B4D"
backgroundColor = "#F8FAF8"
secondaryBackgroundColor = "#E9EFEB"
textColor = "#172A22"
font = "sans serif"
```

**Acceptance:** verified contrast for text, controls and charts; color is not the sole status signal. This is a theme starting point, not a certified accessible palette.

## D12 — Select-to-compare workspace

**Priority: P1 · Effort: M · Integration: table plus compare page.** Select players from the research table and keep that selection across pages. A native side panel/expander is an initial implementation; a custom animated drawer is optional. S03.

```python
import streamlit as st

def compare_selection(view):
    event = st.dataframe(view, hide_index=True, width='stretch',
                         selection_mode='multi-row', on_select='rerun',
                         key='player_selection')
    selected = event.selection.rows[:4]
    ids = view.iloc[selected].player_id.astype(str).tolist()
    st.session_state['compare_ids'] = ids
    with st.expander(f'Compare selected golfers ({len(ids)})', expanded=True):
        st.dataframe(view.iloc[selected], hide_index=True)
```

**Acceptance:** IDs survive sort/filter/page changes; max four selected; selection resets or reconciles when event changes. Test Streamlit selection behavior against installed version. Dependency: F05.

## D13 — Reproducible, shareable research URLs

**Priority: P1 · Effort: S · Integration: query parameters.** Share an event/run/market context rather than a screenshot with hidden settings. Support read-only archived runs and validated player IDs.

```python
from urllib.parse import urlencode

def research_query(event_id, run_id, player_ids, market='outright'):
    allowed = {'outright', 'top5', 'top10', 'matchup'}
    if market not in allowed or len(player_ids) > 4:
        raise ValueError('Unsupported research context')
    return '?' + urlencode({'event': str(event_id), 'run': str(run_id),
                             'players': ','.join(map(str, player_ids)),
                             'market': market})
```

**Acceptance:** untrusted URL values cannot become paths or database fragments; private journal IDs are not exposed; missing archived run gets a clear message. Dependency: B03/B13.

## D14 — Calm live mode with targeted refresh

**Priority: P1 · Effort: M · Integration: live page.** Refresh the scoreboard independently and show time since last actual provider observation. Preserve comparison selection and replay controls. S04/S11/S17.

```python
import streamlit as st

def make_live_panel(read_snapshot, event_id):
    @st.fragment(run_every='60s')
    def panel():
        snapshot, observed_label = read_snapshot(event_id)
        st.caption(f'Last provider observation: {observed_label}')
        st.dataframe(snapshot, hide_index=True, width='stretch')
    return panel
```

**Acceptance:** callback reads published data, not a heavy inference/scraping pipeline; unchanged snapshots do not trigger alerts or animations; stale feed banner remains. Dependency: B07/B12/F08.

## D15 — Inline glossary and first-use research guide

**Priority: P1 · Effort: S · Integration: explanatory controls.** Teach fair odds, SG, EV and uncertainty where they are used. Keep advanced detail in a concise glossary rather than scattering jargon.

```python
import streamlit as st

def odds_help():
    st.number_input('Offered decimal odds', min_value=1.01, value=21.0,
        help='A 1-unit winning stake at 21.0 returns 21 units including stake.')
    with st.expander('How to read this forecast'):
        st.write('Win chance describes the whole confirmed field.')
        st.write('Fair price is 1 divided by probability.')
        st.write('EV is estimated average return per unit at the offered price.')
        st.write('Model uncertainty and missing data can change the estimate.')
```

**Acceptance:** novice can distinguish probability from a ranking and EV from payout; help is keyboard accessible; no guaranteed outcomes. Dependency: F02.

## D16 — Print-ready research brief with evidence footer

**Priority: P2 · Effort: M · Integration: preview report/export.** Create a compact Markdown brief carrying source/cutoff/run IDs and the user's thesis. Existing preview scripts are a useful seam; no email send is required to export.

```python
def research_brief(event, run, notes):
    # Treat notes as plain text; escape markup in richer export implementations.
    return '\n'.join([
        f"# {event['name']} — research brief", '',
        f"Forecast run: {run['id']}",
        f"Evidence cutoff: {run['cutoff_label']}",
        f"Roster: {run['roster_status']}", '',
        '## Research thesis', notes, '',
        '## Evidence', *[f'- {s}' for s in run['source_labels']], '',
        'Estimated probabilities; outcomes and prices can change.'])
```

**Acceptance:** exported brief can reproduce the run; notes/links are safely rendered; omit internal paths and credentials. Dependency: F13/B03. Sending previews remains an explicit user action or separately configured opt-in workflow.
