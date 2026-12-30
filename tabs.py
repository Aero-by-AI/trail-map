# Part of live-weights (5d0d551), cut to what this tool uses. https://github.com/Aero-by-AI/live-weights
import os
import re
import threading

import live_weights as pv


# ===== model_inspection =====
model_inspection_SRV = None
model_inspection_JOB = {'rodando': False, 'tarefa': '', 'modelo': '', 'feitos': 0, 'de': 0, 'erros': [], 'parou': False, 'proc': None}
model_inspection_TRAVA = threading.Lock()
TIPOS_NOVOS = {'34': 'TQ1_0', '35': 'TQ2_0', '39': 'MXFP4', '40': 'NVFP4', '41': 'Q1_0', '42': 'Q2_0'}     # from ggml.h; live_weights only knows up to 30


def _insp_grava(arq, texto):
    os.makedirs(os.path.dirname(arq), exist_ok=True)
    with open(arq + '.tmp', 'w', encoding='utf-8', newline='\n') as s:
        s.write(texto)
    os.replace(arq + '.tmp', arq)


def _insp_modelos():
    """{name: model} from the same file list as the other tabs. The name becomes the model's folder."""
    ms = model_inspection_SRV.model_tabs._modelos()
    nomes = [m['nome'] for m in ms]
    saida = {}
    for m in ms:
        n = m['nome']
        if nomes.count(n) > 1:                       # two files with the same name: the folder tells which is which
            n += ' (' + os.path.basename(os.path.dirname(m['id'])) + ')'
        saida[re.sub(r'[^\w.() -]', '-', n)] = m
    return saida


def _insp_pesos(arq):
    """All the model's tensors, from every part of the file, with the names of the new types."""
    import moe_scanner
    ts = {}
    for a in moe_scanner._partes([arq]):
        ts.update(pv.ler_gguf(a))
    for t in ts.values():
        t['tipo'] = TIPOS_NOVOS.get(t['tipo'], t['tipo'])
    return ts


def _insp_pega(tarefa, modelo, de):
    """One task at a time in this tab: the large reads never compete for the disk."""
    with model_inspection_TRAVA:
        if model_inspection_JOB['rodando']:
            pv.fim('Já há uma leitura em andamento nesta aba.')
        model_inspection_JOB.update(rodando=True, tarefa=tarefa, modelo=modelo, feitos=0, de=de, erros=[], parou=False, proc=None)
