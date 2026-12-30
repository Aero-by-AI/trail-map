"""Tests without a model: small files made on the spot. Run: python tests.py"""
import contextlib
import io
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import tabs
import model_tabs



class MapaDoRastro(unittest.TestCase):
    """The Trail map tab with small files made on the spot: the math, the shapes read from the file, the refusals and what gets stored."""

    def setUp(self):
        self.pasta, self.processo = tempfile.mkdtemp(), model_tabs._mt_processo
        self.addCleanup(shutil.rmtree, self.pasta, True)
        self.srv, self.ms = SimpleNamespace(SES={}, SEM_TRAVA=set(), SO_DONO=set()), {}
        for alvo, k, v in ((model_tabs, 'RM_PASTA', self.pasta + '/rm'), (model_tabs, 'retention_map_SRV', self.srv), (tabs, '_insp_modelos', lambda: self.ms), (model_tabs, '_mt_processo', lambda f, fn, *a: self.sai(*a))):
            p = patch.object(alvo, k, v)
            p.start()
            self.addCleanup(p.stop)
        model_tabs.RM_FALTA.clear()
        model_tabs.MT_JOB['retention_map'].update(rodando=False, erro='')
        tabs.model_inspection_JOB.update(rodando=False, parou=False, proc=None)

    def arquivo(self, nome, pecas):
        """pecas: {name: matrix}; F32 only."""
        s, cab, corpo = (lambda x: struct.pack('<Q', len(x)) + x.encode()), b'', b''
        for n, x in pecas.items():
            x = np.asarray(x, '<f4')
            cab += s(n) + struct.pack(f'<I{x.ndim}Q', x.ndim, *x.shape[::-1]) + struct.pack('<IQ', 0, len(corpo))
            corpo += x.tobytes() + bytes(-x.nbytes % 32)
        cab = b'GGUF' + struct.pack('<IQQ', 3, len(pecas), 0) + cab
        a = os.path.join(self.pasta, nome + '.gguf')
        open(a, 'wb').write(cab + bytes(-len(cab) % 32) + corpo)
        self.ms[nome] = {'id': a, 'nome': nome, 'gb': 0, 'tam': os.path.getsize(a)}
        return a

    def ssm(self, camadas=(0, 2), H=3, junto=True, **troca):
        """Head 0: a = -ln2 and softplus(dt) = 1, half-life of 1 token. Head 1 keeps 1000 times more. Head 2 erases at once and the word has no weight in it."""
        g, p = np.random.default_rng(1), {}
        for c in camadas:
            w = g.normal(size=(H, 8))
            w[2:] = 0
            p[f'blk.{c}.ssm_a'] = -np.log(2) * np.array([1, .001, 500] + [500] * (H - 3))
            p[f'blk.{c}.ssm_dt.bias'] = np.full(H, np.log(np.e - 1))
            p[f'blk.{c}.ssm_beta_alpha.weight' if junto else f'blk.{c}.ssm_alpha.weight'] = np.concatenate([np.full((H, 8), 9.), w]) if junto else w
        return {**p, **troca}

    def sai(self, arq):
        with contextlib.redirect_stdout(io.StringIO()) as f:
            model_tabs._rm_mede(arq)
        return f.getvalue().strip().split('\n')[-1]

    def espera(self):
        t = time.time()
        while model_tabs.MT_JOB['retention_map']['rodando'] and time.time() - t < 5:
            time.sleep(.01)

    def recusa(self, fn, texto):
        with self.assertRaises(SystemExit) as e:
            fn()
        self.assertIn(texto, e.exception.msg)

    def test_meia_vida_e_o_numero_de_passos(self):
        for a, dt, alfa in ((-.03, .4, 0), (-.5, -2., 1.), (-.002, 1., -1.)):
            sobra, n, r = 1., 0, math.exp(a * math.log1p(math.exp(alfa + dt)))      # passo a passo, como o motor
            while sobra > .5:
                sobra, n = sobra * r, n + 1
            self.assertTrue(n - 1 <= model_tabs._rm_meia_vida(a, dt, alfa) <= n + 1e-9)

    def test_conta_com_alfa_junto_ou_sozinho(self):
        for junto, H in ((True, 3), (False, 5)):
            r = json.loads(self.sai(self.arquivo('m', self.ssm(H=H, junto=junto))))
            self.assertEqual((r['cabecas'], [x['l'] for x in r['camadas']], r['alfa']), (H, [0, 2], 'ssm_beta_alpha.weight' if junto else 'ssm_alpha.weight'))
            h = {x[0]: x for x in r['camadas'][0]['h']}
            self.assertAlmostEqual(h[0][1], 1, 3)
            self.assertAlmostEqual(h[1][1], 1000, 0)
            self.assertLess(h[0][2], h[0][1])                    # speeding up forgets sooner, slowing down keeps more
            self.assertGreater(h[0][3], h[0][1])
            self.assertEqual([x[0] for x in r['camadas'][0]['h']][-2:], [0, 1])            # from the one that forgets soonest to the one that keeps most
            self.assertLess(h[0][6], 9)                          # the row is alpha's, not beta's
            self.assertEqual(r['muito'], 2)

    def test_nao_guarda_nada_pede_as_duas_coisas(self):
        p = self.ssm()
        r = json.loads(self.sai(self.arquivo('m', p)))
        self.assertEqual(r['nada'], [[0, 2], [2, 2]])
        p['blk.0.ssm_beta_alpha.weight'][5] = 1                  # now the word weighs on its pace
        self.assertEqual(json.loads(self.sai(self.arquivo('m', p)))['nada'], [[2, 2]])

    def test_recusa_em_uma_frase(self):
        casos = (({'blk.0.attn_q.weight': np.ones((2, 2))}, 'não tem SSM'), (self.ssm(**{'blk.2.ssm_dt.bias': np.ones(4)}), 'SSM da camada 2 está num formato'),
                 (self.ssm(**{'blk.0.ssm_beta_alpha.weight': np.ones((3, 8))}), 'SSM da camada 0 está num formato'), (self.ssm(**{'blk.0.ssm_a': -np.ones((3, 16))}), 'num formato'),
                 (self.ssm(**{'blk.0.ssm_a': np.ones(3)}), 'não aceita'))
        for p, texto in casos:
            self.recusa(lambda: self.sai(self.arquivo('m', p)), texto)

    def test_mede_guarda_e_reabre(self):
        self.arquivo('b', self.ssm())
        self.arquivo('a-sem', {'blk.0.attn_q.weight': np.ones((2, 2))})
        r = model_tabs.retention_map_r_estado(None, {})
        self.assertEqual((r['modelos'], r['modelo'], r['marca'], r['res']), ([['b', ''], ['a-sem', 'Este modelo não tem SSM: não há rastro para medir.']], 'b', '', None))
        self.recusa(lambda: model_tabs.retention_map_r_medir(None, {'modelo': 'a-sem'}), 'não tem SSM')
        self.recusa(lambda: model_tabs.retention_map_r_medir(None, {'modelo': '../x'}), 'não está na lista')
        model_tabs.retention_map_r_medir(None, {'modelo': 'b'})
        self.espera()
        r = model_tabs.retention_map_r_estado(None, {})
        self.assertEqual((r['job']['erro'], r['res']['modelo'], r['res']['cabecas']), ('', 'b', 3))
        self.assertIsNone(model_tabs.retention_map_r_estado(None, {'tem': r['marca']})['res'])          # does not resend what the screen already has
        self.ms['b']['tam'] += 1                                 # the model file changed: the measurement is no longer valid
        self.assertEqual(model_tabs.retention_map_r_estado(None, {})['marca'], '')

    def test_uma_leitura_por_vez_e_so_o_dono(self):
        self.arquivo('b', self.ssm())
        self.recusa(lambda: model_tabs.retention_map_r_parar(None, {}), 'Nada em andamento')
        tabs.model_inspection_JOB['rodando'] = True
        self.recusa(lambda: model_tabs.retention_map_r_medir(None, {'modelo': 'b'}), 'Outra aba está lendo')
        tabs.model_inspection_JOB['rodando'] = False
        model_tabs.retention_map_ligar(self.srv)
        self.assertEqual(self.srv.SO_DONO, {'retention_map_medir', 'retention_map_parar'})
        self.assertEqual(self.srv.SEM_TRAVA, set(model_tabs.retention_map_rotas()))

    @unittest.skipUnless(sys.platform == 'linux', 'so no Linux')
    def test_no_processo_a_parte(self):
        self.assertEqual(json.loads(self.processo('retention_map', '_rm_mede', self.arquivo('b', self.ssm())))['cabecas'], 3)


if __name__ == '__main__':
    unittest.main(warnings='ignore')
