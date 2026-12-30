# Part of live-weights (5d0d551), cut to what this tool uses. https://github.com/Aero-by-AI/live-weights
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

import live_weights as pv
import tabs
AQUI = os.path.dirname(os.path.abspath(__file__))
LISTA = {'quando': 0, 'itens': []}


def _pastas():
    """The folders with GGUF files: PESOS_MODELS, then trace/pastas.json (a list), then ~/models."""
    if os.environ.get('PESOS_MODELS'):
        return [p for p in os.environ['PESOS_MODELS'].split(os.pathsep) if p]
    try:
        return json.load(open(os.path.join(AQUI, 'trace', 'pastas.json'), encoding='utf-8'))
    except (OSError, ValueError):
        return [os.path.expanduser('~/models')]


def _modelos():
    """GGUF files in the folders listed in trace/pastas.json. Left out: image projectors, drafts, embeddings and skeleton pieces."""
    if time.time() - LISTA['quando'] > 60:
        it = {}
        for p in _pastas():
            for a in glob.glob(os.path.join(p, '**', '*.gguf'), recursive=True):
                n = os.path.basename(a)
                m = re.match(r'(.*)-(\d{5})-of-(\d{5})\.gguf$', n)
                if re.search(r'mmproj|mtp-|draft|dflash|embed|rerank|bge-|nofullattn', n, re.I) or m and m.group(2) != '00001':
                    continue
                tam = sum(os.stat(x).st_size for x in (glob.glob(glob.escape(a[:a.rindex('-00001-of-')]) + '-*.gguf') if m else [a]))
                it[a] = {'id': a, 'nome': m.group(1) if m else n[:-5], 'gb': round(tam / 1e9, 1), 'tam': tam}
        LISTA.update(quando=time.time(), itens=sorted(it.values(), key=lambda x: x['tam']))
    return LISTA['itens']


# ===== method_tools =====
MT_NOMES = ('tensor_map', 'word_set', 'coord_tokens', 'effect_test', 'edit_pair', 'edit_bisect')
MT_JOB = {f: {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''} for f in MT_NOMES}


def _mt_passo(f, texto, feitos=None, de=None):
    MT_JOB[f]['passo'] = texto
    if de:
        MT_JOB[f]['pct'] = min(99, round(100 * feitos / de))


def _mt_processo(f, funcao, *args):
    """One large reading at a time, shared with those of Model inspection. Returns the last line."""
    J = tabs.model_inspection_JOB
    p = subprocess.Popen([*(['nice', '-n', '19'] if shutil.which('nice') else []), sys.executable, '-B', '-c', f'import sys, model_tabs; model_tabs.{funcao}(*sys.argv[1:])', *map(str, args)],
                         cwd=os.path.dirname(os.path.abspath(__file__)), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                         env=dict(os.environ, OMP_NUM_THREADS='6', OPENBLAS_NUM_THREADS='6', PYTHONIOENCODING='utf-8'))
    J['proc'] = p
    if J['parou']:
        p.terminate()
    ultima = ''
    for l in p.stdout:
        m = re.fullmatch(r'passo (\d+) (\d+)\s*', l)
        if m:
            _mt_passo(f, MT_JOB[f]['passo'], int(m.group(1)), int(m.group(2)))
        elif l.strip():
            ultima = l.strip()
    if p.wait():
        pv.fim('Parado.' if J['parou'] else ultima[:400] or f'código {p.returncode}')
    return ultima


def _mt_leitura(f, nome, roda, passo):
    """Like pv.iniciar, without the weights reservation: it only reads the file."""
    tabs._insp_pega('vizinhas', nome, 0)

    def vai():
        try:
            roda()
            MT_JOB[f]['fim'] = time.strftime('%H:%M:%S')
        except (Exception, SystemExit) as e:
            MT_JOB[f]['erro'] = getattr(e, 'msg', None) or f'{type(e).__name__}: {e}'
        finally:
            tabs.model_inspection_JOB['rodando'] = False
            MT_JOB[f]['rodando'] = False
    MT_JOB[f].update(rodando=True, erro='', pct=0, fim='', passo=passo)
    threading.Thread(target=vai, daemon=True).start()
    return {'ok': True}


# ===== retention_map =====
"""Trail map: how long each SSM head tends to retain, only from the weights in the file. Nothing goes through the model.
Engine math (gufo 0.42, qwen4exp_model/reference.cpp:290): retention per token = exp(a * softplus(alfa + dt)), a < 0; alfa = W.x depends on the word and is zero here.
Half-life = tokens until the trace falls to half by forgetting alone; rewriting (beta) erases more and is not included.
The shapes come from the file's table. alfa comes alone (ssm_alpha) or after beta in the same tensor (ssm_beta_alpha), as in weights.cpp:206."""
retention_map_SRV = None
RM = 'retention_map'
RM_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), RM)
RM_MUITO = 100                                         # tokens: "retains more than 100"
RM_NADA = (.01, .01)                                   # retains nothing: less than 1% of the trace is left after one token, and the word weighs less than 1% of normal in the rate
RM_FALTA, RM_TRAVA = {}, threading.Lock()              # {model: ((path, size), why it cannot be done)}
MT_JOB[RM] = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''}


def _rm_meia_vida(a, dt, alfa=0.):
    return np.minimum(np.log(2) / (-a * np.logaddexp(0, alfa + dt)), 1e12)


def _rm_formas(ts):
    """(heads, [(layer, a, dt, alfa tensor, its first row)]) or the refusal in one sentence."""
    camadas = sorted(int(m[1]) for m in (re.fullmatch(r'blk\.(\d+)\.ssm_a', n) for n in ts) if m)
    if not camadas:
        pv.fim('Este modelo não tem SSM: não há rastro para medir.')
    saida, H = [], ts[f'blk.{camadas[0]}.ssm_a']['n']
    for c in camadas:
        a, dt, junto, so = (ts.get(f'blk.{c}.{f}') for f in ('ssm_a', 'ssm_dt.bias', 'ssm_beta_alpha.weight', 'ssm_alpha.weight'))
        alfa, linhas = (junto, 2 * H) if junto else (so, H)
        if not (dt and alfa and a['dims'] == dt['dims'] == [H] and len(alfa['dims']) == 2 and alfa['dims'][1] == linhas and all(t['tipo'] in pv.LEITURA for t in (a, dt, alfa))):
            pv.fim(f'O SSM da camada {c} está num formato que esta aba não conhece.')
        saida.append((c, a, dt, alfa, linhas - H))
    return H, saida


def _rm_mede(arq):
    """Runs in another process."""
    le = lambda t, i, n: pv.ler_disco(t, i, n).astype(np.float64)
    H, pecas = _rm_formas(tabs._insp_pesos(arq))
    curto, camadas = (lambda x: float(f'{x:.4g}')), []
    for k, (c, a, dt, alfa, linha) in enumerate(pecas):
        d = alfa['dims'][0]
        a, dt, w = le(a, 0, H), le(dt, 0, H), np.linalg.norm(le(alfa, linha * d, H * d).reshape(H, d), axis=1)
        if not (np.isfinite([a, dt, w]).all() and (a < 0).all()):
            pv.fim(f'O SSM da camada {c} tem números que esta conta não aceita.')
        camadas.append((c, a, dt, w, _rm_meia_vida(a, dt)))
        print('passo', k + 1, len(pecas), flush=True)
    V, W = (np.array([x[i] for x in camadas]) for i in (4, 3))
    nada = (V < np.log(2) / -np.log(RM_NADA[0])) & (W < RM_NADA[1] * np.median(W))
    print(json.dumps({
        'cabecas': H, 'alfa': 'ssm_beta_alpha.weight' if pecas[0][4] else 'ssm_alpha.weight',
        'mediana': curto(np.median(V)), 'muito': int((V > RM_MUITO).sum()), 'nada': [[camadas[i][0], int(h)] for i, h in np.argwhere(nada)],
        'camadas': [{'l': c, 'mediana': curto(np.median(v)), 'muito': int((v > RM_MUITO).sum()), 'alfa': curto(np.median(w)),
                     'h': [[int(i), *(curto(_rm_meia_vida(a[i], dt[i], k)) for k in (0, 2, -2)), curto(a[i]), curto(dt[i]), curto(w[i])] for i in np.argsort(v, kind='stable')]}
                    for c, a, dt, w, v in camadas]}))


def _rm_modelos():
    """[[name, why it cannot be done or '']]: the tensor table of each file is read only once."""
    ms = tabs._insp_modelos()
    with RM_TRAVA:
        for n, m in ms.items():
            if RM_FALTA.get(n, (None,))[0] != (m['id'], m['tam']):
                try:
                    _rm_formas(tabs._insp_pesos(m['id']))
                    f = ''
                except (Exception, SystemExit) as e:
                    f = getattr(e, 'msg', None) or 'Não consegui ler o arquivo deste modelo.'
                RM_FALTA[n] = ((m['id'], m['tam']), f)
        return sorted(([n, RM_FALTA[n][1]] for n in ms), key=lambda x: (bool(x[1]), x[0].lower()))


def _rm_arq(nome):
    return os.path.join(RM_PASTA, nome + '.json')


def retention_map_r_estado(_, q):
    ms, todos, s = _rm_modelos(), tabs._insp_modelos(), retention_map_SRV.SES.get('s')
    aqui = os.path.realpath(s.modelo) if s else ''
    carregado = next((n for n in todos if os.path.realpath(todos[n]['id']) == aqui), '')
    serve = [n for n, f in ms if not f]
    nome = next((n for n in (str(q.get('modelo') or ''), carregado, *serve) if n in serve), '')
    r = {'job': dict(MT_JOB[RM]), 'modelos': ms, 'carregado': carregado, 'modelo': nome, 'marca': '', 'res': None}
    try:
        marca = f'{nome}|{os.stat(_rm_arq(nome)).st_mtime_ns}|{todos[nome]["tam"]}'
        x = None if q.get('tem') == marca else json.load(open(_rm_arq(nome), encoding='utf-8'))
        if x is None or x['tam'] == todos[nome]['tam']:        # otherwise the model file changed after the measurement
            r.update(marca=marca, res=x)
    except (OSError, ValueError, KeyError):
        pass
    return r


def retention_map_r_medir(_, q):
    nome, ms = str(q.get('modelo') or ''), tabs._insp_modelos()
    if nome not in ms:
        pv.fim('Este modelo não está na lista.')
    falta = dict(_rm_modelos()).get(nome)
    if falta:
        pv.fim(falta)
    if tabs.model_inspection_JOB['rodando']:
        pv.fim('Outra aba está lendo um arquivo de modelo. Espere ela terminar.')
    m = ms[nome]

    def roda():
        r = json.loads(_mt_processo(RM, '_rm_mede', m['id']))
        tabs._insp_grava(_rm_arq(nome), json.dumps(dict(r, modelo=nome, tam=m['tam'], quando=time.strftime('%d/%m %H:%M'))))
    return _mt_leitura(RM, nome, roda, 'lendo o SSM de ' + nome)


def retention_map_r_parar(_, q):
    if not MT_JOB[RM]['rodando']:
        pv.fim('Nada em andamento.')
    tabs.model_inspection_JOB['parou'] = True
    if tabs.model_inspection_JOB['proc']:
        tabs.model_inspection_JOB['proc'].terminate()
    return {'ok': True}


def retention_map_rotas():
    return {'retention_map_estado': retention_map_r_estado, 'retention_map_medir': retention_map_r_medir, 'retention_map_parar': retention_map_r_parar}


def retention_map_ligar(srv):
    global retention_map_SRV
    retention_map_SRV = srv
    srv.SEM_TRAVA.update(retention_map_rotas())
    srv.SO_DONO.update({'retention_map_medir', 'retention_map_parar'})


# ===== circuit_maker =====
MT_JOB['circuit_maker'] = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''}
