"""Public research companion. Only aggregate statistics and fixed fictional cases."""
import json
from pathlib import Path
from shiny import App, ui
root = Path(__file__).parent

def page(local=False):
    template = (root/'page.html').read_text(encoding='utf8')
    summary = json.loads((root/'summary.json').read_text(encoding='utf8'))
    return template.replace('DATA_JSON',json.dumps(summary,ensure_ascii=False,allow_nan=False).replace('</','<\\/')).replace('LOCAL_MODE',json.dumps(local))

def server(input, output, session):
    pass

app = App(ui.page_fluid(ui.HTML(page()),title='Sepsis • AKI research | 6–24 h'), server)

