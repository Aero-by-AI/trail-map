# Part of live-weights (5d0d551), cut to what this tool uses. https://github.com/Aero-by-AI/live-weights
"""Trail map: the server. Run it and open the address it prints."""
import argparse
import ipaddress
import json
import os
import re
import sys
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from urllib.parse import parse_qs
from urllib.parse import urlparse

import tabs
import model_tabs

AQUI = os.path.dirname(os.path.abspath(__file__))
REDES = [ipaddress.ip_network(r) for r in os.environ.get('PESOS_REDES', '127.0.0.0/8').split(',')]
SES = {'s': None, 'pid': None}
# Routes that leave an edit on or touch what the owner did: UI (browser) only. A guard against mistakes, not against attacks.
SEM_TRAVA, SO_DONO = set(), set()
ROTAS = {}
ROTAS.update(model_tabs.retention_map_rotas())


PAGINAS = ['retention_map']


def _pagina(nome):
    """The part of panel.html that belongs to one page."""
    p = re.split(rb'(?m)^<!-- ===== \w+ (\w+) \(\w+ \w+\.html\) ===== -->\n', open(os.path.join(AQUI, 'panel.html'), 'rb').read())
    return dict(zip([n.decode() for n in p[1::2]], p[2::2]))[nome]


class Pedido(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _envia(self, codigo, corpo, tipo='application/json'):
        dados = corpo if isinstance(corpo, bytes) else json.dumps(corpo).encode()
        if tipo == 'text/html' and urlparse(self.path).path != '/':
            i = dados.rfind(b'</body>')
            dados = dados[:i] + b'<script src="/bindings.js"></script>' + dados[i:]
        self.send_response(codigo)
        self.send_header('Content-Type', tipo + '; charset=utf-8')
        self.send_header('Content-Length', str(len(dados)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(dados)

    def _trata(self, corpo):
        if not any(ipaddress.ip_address(self.client_address[0]) in r for r in REDES):
            return self._envia(403, {'erro': 'local network only'})
        origem = self.headers.get('Origin')
        if origem and urlparse(origem).netloc != self.headers.get('Host'):              # a page of another site cannot send requests here
            return self._envia(403, {'erro': 'request from another site'})
        u = urlparse(self.path)
        if u.path == '/':
            return self._envia(200, _pagina('panel'), 'text/html')
        if u.path in ('/panel.css', '/bindings.js'):
            return self._envia(200, open(os.path.join(AQUI, u.path[1:]), 'rb').read(), 'text/css' if u.path.endswith('.css') else 'text/javascript')
        if u.path[1:] in PAGINAS:
            return self._envia(200, _pagina(u.path[1:]), 'text/html')
        nome = u.path.replace('/api/', '', 1)
        if not u.path.startswith('/api/') or nome not in ROTAS:
            return self._envia(404, {'erro': 'not found'})
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        q.update(corpo or {})
        try:
            self._envia(200, ROTAS[nome](None, q))
        except SystemExit as e:
            self._envia(400, {'erro': getattr(e, 'msg', 'erro')})
        except Exception as e:
            self._envia(500, {'erro': f'{type(e).__name__}: {e}'})

    def do_GET(self):
        self._trata(None)

    def do_POST(self):
        n = int(self.headers.get('Content-Length') or 0)
        self._trata(json.loads(self.rfile.read(n) or b'{}'))


def ligar():
    """Connects the modules to this server."""
    eu = sys.modules[__name__]
    model_tabs.retention_map_ligar(eu)
    tabs.model_inspection_SRV = eu


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Shows how long each SSM head of a model tends to remember, from the model file alone.')
    p.add_argument('folders', nargs='*', help='folders with your GGUF files (default: PESOS_MODELS, then ~/models)')
    p.add_argument('--port', type=int, default=8771)
    a = p.parse_args()
    if a.folders:
        os.environ['PESOS_MODELS'] = os.pathsep.join(map(os.path.abspath, a.folders))
    ligar()
    # only this computer, unless PESOS_REDES names other networks
    casa = '0.0.0.0' if os.environ.get('PESOS_REDES') else '127.0.0.1'
    print(f'Trail map: http://127.0.0.1:{a.port}', flush=True)
    ThreadingHTTPServer((casa, a.port), Pedido).serve_forever()
