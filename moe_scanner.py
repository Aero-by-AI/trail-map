# Part of live-weights (5d0d551), cut to what this tool uses. https://github.com/Aero-by-AI/live-weights
import glob
import os
import re


def _partes(arqs):
    """One part of a split file brings the others along."""
    todos = []
    for a in arqs:
        achou = sorted(glob.glob(a)) or [a]
        for x in achou:
            m = re.search(r'-(\d{5})-of-(\d{5})\.gguf$', x)
            if m:
                todos += sorted(glob.glob(x[:m.start()] + '-' + '?' * 5 + '-of-' + m.group(2) + '.gguf'))
            else:
                todos.append(x)
    vistos, saida = set(), []
    for x in todos:
        r = os.path.realpath(x)
        if r not in vistos:
            vistos.add(r)
            saida.append(r)
    return saida
