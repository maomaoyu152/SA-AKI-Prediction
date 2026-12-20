"""Serve the study calculator in an isolated document, outside Shiny input bindings."""
import json
from pathlib import Path
from shiny import App, ui

root = Path(__file__).resolve().parent

def page():
    template = (root / 'page.html').read_text(encoding='utf8')
    summary = json.loads((root / 'summary.json').read_text(encoding='utf8'))
    assert set(summary) == {'Direct','GRU','Ridge','RCS','ig','coverage','shap','seeds'}
    data = json.dumps(summary, ensure_ascii=False, allow_nan=False).replace('</','<\\/')
    html = template.replace('DATA_JSON', data).replace('LOCAL_MODE', 'false')
    scripts = '\n'.join((root / name).read_text('utf8') for name in ('engine.js','form.js'))
    assert '</script' not in scripts.lower()
    policy = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
              "connect-src 'none'; form-action 'none'; base-uri 'none'; object-src 'none'")
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="referrer" content="no-referrer">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<meta http-equiv="Content-Security-Policy" content="{policy}">'
            '<title>Sepsis &amp; AKI</title></head><body><script>'+scripts+'</script>'
            +html+'</body></html>')

def server(input, output, session):
    pass

# The sandbox is opaque-origin and cannot talk to the server. Only links to
# the cited resources may open a new browser tab, without access to this page.
frame = ui.tags.iframe(
    title='Sepsis & AKI', sandbox='allow-scripts allow-downloads allow-popups allow-popups-to-escape-sandbox',
    srcdoc=page(), style='display:block;position:fixed;inset:0;width:100%;height:100%;border:none')
app = App(ui.page_fluid(frame, title='Sepsis & AKI | 6–24 h'), server)
