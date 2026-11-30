import time
import html
import streamlit as st
from model import Translator, ARTIFACT_DIR, REQUIRED

st.set_page_config(page_title='Anuvaad AI | English to Hindi', page_icon='🌐', layout='wide', initial_sidebar_state='collapsed')

@st.cache_resource(show_spinner=False)
def load_translator():
    return Translator()

for key, value in {'source':'', 'result':'', 'translated_source':'', 'history':[], 'elapsed':0.0, 'dark_mode':False}.items():
    if key not in st.session_state: st.session_state[key] = value

# Session-local theme switch; no server-wide configuration changes.
def toggle_theme():
    st.session_state.dark_mode = not st.session_state.dark_mode

palette = (dict(bg='#0F172A', surface='#172238', input='#202D44', text='#E8EEF9', muted='#A5B4CC', border='#34445F', accent='#818CF8', code='#202D44')
           if st.session_state.dark_mode else
           dict(bg='#F8FAFC', surface='#FFFFFF', input='#EEF2FF', text='#17233C', muted='#52627B', border='#DCE3EF', accent='#4F46E5', code='#EEF2FF'))
css = """
<style>
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {background:VAR_BG !important;color:VAR_TEXT !important;}
.stApp {--text-color:VAR_TEXT;--background-color:VAR_BG;--secondary-background-color:VAR_INPUT;--primary-color:VAR_ACCENT;color-scheme:VAR_SCHEME;}
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stVerticalBlock"] > [data-testid="stContainer"] {border-color:VAR_BORDER !important;}
[data-testid="stVerticalBlockBorderWrapper"] > div, [data-testid="stVerticalBlockBorderWrapper"] {background-color:VAR_SURFACE;border-radius:14px;}
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p, [data-testid="stHeading"], [data-testid="stHeading"] h2, [data-testid="stHeading"] h3, [data-testid="stWidgetLabel"] p {color:VAR_TEXT;}
[data-testid="stCaptionContainer"] p {color:VAR_MUTED !important;}
[data-baseweb="textarea"], [data-baseweb="textarea"] textarea {background:VAR_INPUT !important;color:VAR_TEXT !important;border-color:VAR_BORDER !important;}
textarea::placeholder {color:VAR_MUTED !important;}
.stButton button:not([kind="primary"]), .stDownloadButton button {background:VAR_SURFACE !important;color:VAR_TEXT !important;border-color:VAR_BORDER !important;}
.stButton button[kind="primary"] {background:#4F46E5 !important;color:white !important;border-color:#4F46E5 !important;}
.stButton button[kind="primary"] p {color:white !important;}
.stButton button:disabled {opacity:.5;}
[data-baseweb="tab-list"] {background:VAR_BG !important;}
[data-baseweb="tab"] {color:VAR_MUTED !important;}
[data-baseweb="tab"][aria-selected="true"] {color:VAR_ACCENT !important;}
[data-baseweb="tab-highlight"] {background:VAR_ACCENT !important;}
[data-testid="stCodeBlock"], [data-testid="stCodeBlock"] pre, [data-testid="stCodeBlock"] code {background:VAR_CODE !important;color:VAR_TEXT !important;}
[data-testid="stToolbar"] button, [data-testid="stHeader"] button, [data-testid="stCodeBlock"] button {color:VAR_TEXT !important;}
[data-testid="stAlert"] p {color:VAR_TEXT !important;}
</style>
"""
for key, value in palette.items():
    css = css.replace('VAR_' + key.upper(), value)
css = css.replace('VAR_SCHEME', 'dark' if st.session_state.dark_mode else 'light')
st.markdown(css, unsafe_allow_html=True)

st.markdown('''<style>
.block-container{max-width:1160px;padding-top:2rem;padding-bottom:3rem}
.hero{background:linear-gradient(115deg,#101b36,#24356a 65%,#4438a0);color:#fff;padding:clamp(22px,4vw,48px);border-radius:24px;margin:12px 0 26px;box-shadow:0 12px 35px #101b3620}
.hero h1{color:white;font-size:clamp(30px,5vw,48px);line-height:1.12;margin:12px 0;font-weight:750;letter-spacing:-1.6px;padding:0}
.hero p{color:#dbe4ff;font-size:17px;max-width:670px;margin:8px 0 20px}
.eyebrow{color:#c7d2fe;font-size:11px;font-weight:750;letter-spacing:2px}
.pill{display:inline-block;font-size:12px;padding:6px 12px;background:#ffffff15;border:1px solid #ffffff30;border-radius:30px;margin:3px 5px 0 0;color:#e0e7ff}
.brand{font-weight:800;font-size:25px;letter-spacing:-1px}.brand span{color:#6366f1}
.output{font-size:24px;line-height:1.65;min-height:150px;overflow-wrap:anywhere;white-space:pre-wrap;padding:10px 0;font-family:system-ui,sans-serif}
.muted{opacity:.65;font-size:14px}.footer{opacity:.65;text-align:center;font-size:12px;padding:24px 0}
[data-testid="stMetricValue"]{font-size:25px} .stButton button,.stDownloadButton button{border-radius:12px;min-height:42px}
</style>''', unsafe_allow_html=True)

brand, controls = st.columns([3,1])
with brand:
    st.markdown('<div class="brand">◈ Anuvaad <span>AI</span></div>', unsafe_allow_html=True)
    st.caption('NEURAL MACHINE TRANSLATION STUDIO')
with controls:
    st.button('☀️ Light mode' if st.session_state.dark_mode else '🌙 Dark mode',
              on_click=toggle_theme, use_container_width=True, key='theme_switch')

st.markdown('''<div class="hero"><div class="eyebrow">ENGLISH → HINDI / DEEP LEARNING</div><h1>Language without barriers.</h1><p>Explore English to Hindi translation powered by a custom neural sequence-to-sequence model.</p><span class="pill">BiLSTM encoder</span><span class="pill">Luong attention</span><span class="pill">PyTorch</span></div>''', unsafe_allow_html=True)

missing = [name for name in REQUIRED if not (ARTIFACT_DIR / name).is_file()]
translator = None
if missing:
    st.warning('Model setup required. Add the following trained files to model_resources/ to enable translation: ' + ', '.join(missing))
else:
    try:
        with st.spinner('Loading translation model…'):
            translator = load_translator()
    except Exception as exc:
        st.error(f'Could not load the model: {exc}')

translate_tab, history_tab = st.tabs(['✦ Translator', '◷ History'])

def set_example(text):
    st.session_state.source = text
    st.session_state.result = ''
    st.session_state.translated_source = ''

def clear():
    set_example('')

with translate_tab:
    st.caption('TRY AN EXAMPLE')
    examples = ['How are you?', 'What is your name?', 'India is a beautiful country.']
    for col, example in zip(st.columns(3), examples):
        col.button(example, on_click=set_example, args=(example,), use_container_width=True)
    left,right = st.columns(2, gap='medium')
    with left:
        with st.container(border=True):
            st.subheader('English')
            st.caption('SOURCE LANGUAGE · EN')
            source = st.text_area('English sentence', key='source', height=185, placeholder='Type an English sentence here…', label_visibility='collapsed', max_chars=1000)
            limit = translator.config['max_len'] - 2 if translator else 38
            count = translator.count(source) if translator and source.strip() else 0
            st.caption(f'{count} / {limit} BPE tokens' if translator else 'Model token counter available after setup')
            if translator: st.progress(min(count / limit, 1.0))
            if count > limit: st.warning('Sentence exceeds the model token limit.')
            run, reset = st.columns([3,1])
            submit = run.button('Translate to Hindi →', type='primary', use_container_width=True, disabled=not translator or not source.strip() or count>limit)
            reset.button('Clear', on_click=clear, use_container_width=True)
    if submit:
        try:
            with st.spinner('Translating…'):
                start = time.perf_counter()
                result = translator.translate(source)
                st.session_state.elapsed = time.perf_counter()-start
                st.session_state.result = result
                st.session_state.translated_source = source
                st.session_state.history.insert(0, (source, result))
                st.session_state.history = st.session_state.history[:30]
        except Exception as exc:
            st.session_state.result = ''
            st.error(f'Translation failed: {exc}')
    with right:
        with st.container(border=True):
            st.subheader('हिन्दी · Hindi')
            st.caption('TARGET LANGUAGE · HI')
            result = st.session_state.result if st.session_state.translated_source == source else ''
            if result:
                st.markdown('<div class="output">'+html.escape(result)+'</div>', unsafe_allow_html=True)
                st.caption(f'Generated in {st.session_state.elapsed:.2f} seconds on CPU')
                st.code(result, language=None, wrap_lines=True)
                st.download_button('Download Hindi text', result, file_name='translation.txt', mime='text/plain', use_container_width=True)
            else:
                st.markdown('<div class="output muted">आपका अनुवाद यहाँ दिखाई देगा।<br>Your translation will appear here.</div>', unsafe_allow_html=True)
    st.caption('Experimental translation model. Results may contain errors; use short sentences and verify important translations.')
with history_tab:
    st.subheader('Recent translations')
    if st.button('Clear history'): st.session_state.history = []
    if not st.session_state.history: st.info('Your translations will appear here during this session.')
    for en,hi in st.session_state.history:
        with st.container(border=True):
            st.write(en)
            st.write(hi)
st.markdown('<div class="footer">ANUVAAD AI · Built with Streamlit & PyTorch · Experimental NLP project</div>', unsafe_allow_html=True)
