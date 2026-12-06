"""Testes dos utilitários da Q2 (sem carregar TensorFlow)."""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from q2_face_recognition.comum import (
    DESCONHECIDO,
    INDEFINIDO,
    BaseFaces,
    ProcessadorAssincrono,
    RastreadorRotulos,
    calcular_centroides,
    carregar_base,
    carregar_imagem,
    iou_caixas,
    listar_imagens,
    normalizar,
    pessoas_do_dataset,
    prever,
    recortar_rosto,
    resolver_cache_facenet,
    selecionar_maior_rosto,
)


def _base_simples() -> BaseFaces:
    """Base 2-D: Ana = eixo x, Bruno = eixo y (fácil de raciocinar)."""
    return BaseFaces(
        nomes=("Ana", "Bruno"),
        centroides=np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        embeddings=np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        rotulos=("Ana", "Bruno"),
        contagens=(1, 1),
    )


class TestNormalizar(unittest.TestCase):
    def test_normaliza(self) -> None:
        np.testing.assert_allclose(normalizar([3.0, 4.0]), [0.6, 0.8], atol=1e-6)

    def test_vetor_zero(self) -> None:
        with self.assertRaises(ValueError):
            normalizar([0.0, 0.0])

    def test_vetor_vazio(self) -> None:
        with self.assertRaises(ValueError):
            normalizar([])

    def test_valores_nao_finitos(self) -> None:
        with self.assertRaises(ValueError):
            normalizar([1.0, float("nan")])


class TestIoUCaixas(unittest.TestCase):
    def test_identicas(self) -> None:
        self.assertAlmostEqual(iou_caixas((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)

    def test_disjuntas(self) -> None:
        self.assertAlmostEqual(iou_caixas((0, 0, 10, 10), (50, 50, 10, 10)), 0.0)

    def test_sobreposicao_parcial(self) -> None:
        self.assertAlmostEqual(iou_caixas((0, 0, 10, 10), (5, 0, 10, 10)), 1 / 3)

    def test_caixa_invalida(self) -> None:
        self.assertEqual(iou_caixas((0, 0, 0, 10), (0, 0, 10, 10)), 0.0)


class TestRecorte(unittest.TestCase):
    def test_recorte_com_margem(self) -> None:
        imagem = np.zeros((100, 100, 3), dtype=np.uint8)
        recorte = recortar_rosto(imagem, (40, 40, 20, 20), margem=0.1)
        self.assertEqual(recorte.shape, (24, 24, 3))

    def test_recorte_na_borda(self) -> None:
        imagem = np.zeros((100, 100, 3), dtype=np.uint8)
        recorte = recortar_rosto(imagem, (0, 0, 20, 20), margem=0.5)
        self.assertEqual(recorte.shape, (30, 30, 3))

    def test_caixa_invalida(self) -> None:
        imagem = np.zeros((100, 100, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            recortar_rosto(imagem, (10, 10, 0, 10))

    def test_imagem_invalida(self) -> None:
        with self.assertRaises(ValueError):
            recortar_rosto(np.zeros((10, 10), dtype=np.uint8), (0, 0, 5, 5))


class TestSelecionarMaiorRosto(unittest.TestCase):
    def test_escolhe_maior_area(self) -> None:
        deteccoes = [
            {"box": (0, 0, 10, 10), "confidence": 0.99},
            {"box": (0, 0, 40, 40), "confidence": 0.90},
        ]
        self.assertEqual(selecionar_maior_rosto(deteccoes)["box"], (0, 0, 40, 40))

    def test_ignora_caixas_invalidas(self) -> None:
        deteccoes = [{"box": (0, 0, 0, 10)}, {"box": (0, 0, 30, 30)}]
        self.assertEqual(selecionar_maior_rosto(deteccoes)["box"], (0, 0, 30, 30))

    def test_lista_vazia(self) -> None:
        self.assertIsNone(selecionar_maior_rosto([]))


class TestBaseFaces(unittest.TestCase):
    def test_base_valida(self) -> None:
        _base_simples().validar()

    def test_nomes_duplicados(self) -> None:
        base = BaseFaces(
            nomes=("Ana", "Ana"),
            centroides=np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
            embeddings=np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
            rotulos=("Ana", "Ana"),
            contagens=(1, 1),
        )
        with self.assertRaises(ValueError):
            base.validar()

    def test_embedding_sem_norma_unitaria(self) -> None:
        base = _base_simples()
        invalida = BaseFaces(
            nomes=base.nomes,
            centroides=base.centroides,
            embeddings=base.embeddings * 2,
            rotulos=base.rotulos,
            contagens=base.contagens,
        )
        with self.assertRaises(ValueError):
            invalida.validar()

    def test_centroide_inconsistente(self) -> None:
        base = _base_simples()
        trocada = BaseFaces(
            nomes=base.nomes,
            centroides=base.centroides[::-1].copy(),
            embeddings=base.embeddings,
            rotulos=base.rotulos,
            contagens=base.contagens,
        )
        with self.assertRaises(ValueError):
            trocada.validar()

    def test_contagem_inconsistente(self) -> None:
        base = _base_simples()
        errada = BaseFaces(
            nomes=base.nomes,
            centroides=base.centroides,
            embeddings=base.embeddings,
            rotulos=base.rotulos,
            contagens=(2, 0),
        )
        with self.assertRaises(ValueError):
            errada.validar()

    def test_calcular_centroides(self) -> None:
        embeddings = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        centroides = calcular_centroides(embeddings, ("Ana", "Ana"), ("Ana",))
        np.testing.assert_allclose(centroides[0], normalizar([0.5, 0.5]), atol=1e-6)

    def test_salvar_e_carregar(self) -> None:
        with tempfile.TemporaryDirectory() as pasta:
            caminho = Path(pasta) / "base.npz"
            base = _base_simples()
            base.salvar(caminho)

            self.assertTrue(caminho.is_file())
            meta_path = caminho.with_suffix(".meta.json")
            self.assertTrue(meta_path.is_file())
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(len(meta["sha256"]), 64)
            self.assertEqual(meta["pessoas"], ["Ana", "Bruno"])

            carregada = carregar_base(caminho)
            self.assertEqual(carregada.nomes, base.nomes)
            np.testing.assert_allclose(carregada.centroides, base.centroides)
            self.assertEqual(carregada.metadados["sha256"], meta["sha256"])

    def test_carregar_arquivo_ausente(self) -> None:
        with self.assertRaises(FileNotFoundError):
            carregar_base("/caminho/que/nao/existe/base.npz")

    def test_rejeita_npz_com_pickle(self) -> None:
        with tempfile.TemporaryDirectory() as pasta:
            caminho = Path(pasta) / "malicioso.npz"
            np.savez(
                caminho,
                nomes=np.asarray(["Ana"], dtype=object),
                centroides=np.zeros((1, 2)),
                embeddings=np.zeros((1, 2)),
                rotulos=np.asarray(["Ana"], dtype=object),
                contagens=np.asarray([1]),
            )
            with self.assertRaises(ValueError):
                carregar_base(caminho, verificar_hash=False)

    def test_rejeita_adulteracao_pelo_hash(self) -> None:
        with tempfile.TemporaryDirectory() as pasta:
            caminho = Path(pasta) / "base.npz"
            _base_simples().salvar(caminho)
            with caminho.open("ab") as arquivo:
                arquivo.write(b"\x00")
            with self.assertRaises(ValueError):
                carregar_base(caminho)


class TestPrever(unittest.TestCase):
    def test_reconhece_pessoa(self) -> None:
        previsao = prever([1.0, 0.0], _base_simples())
        self.assertEqual(previsao.nome, "Ana")
        self.assertAlmostEqual(previsao.similaridade, 1.0)
        self.assertTrue(previsao.reconhecido)

    def test_desconhecido_abaixo_do_limiar(self) -> None:
        previsao = prever([0.7, 0.7], _base_simples(), limiar=0.8)
        self.assertEqual(previsao.nome, DESCONHECIDO)
        self.assertFalse(previsao.reconhecido)

    def test_ambiguidade_entre_duas_pessoas(self) -> None:
        previsao = prever([1.0, 0.99], _base_simples(), limiar=0.6, margem=0.05)
        self.assertEqual(previsao.nome, INDEFINIDO)
        self.assertFalse(previsao.reconhecido)

    def test_limiar_invalido(self) -> None:
        with self.assertRaises(ValueError):
            prever([1.0, 0.0], _base_simples(), limiar=1.5)

    def test_base_vazia(self) -> None:
        vazia = BaseFaces(
            nomes=(),
            centroides=np.zeros((0, 2), dtype=np.float32),
            embeddings=np.zeros((0, 2), dtype=np.float32),
            rotulos=(),
            contagens=(),
        )
        with self.assertRaises(ValueError):
            prever([1.0, 0.0], vazia)


class TestRastreador(unittest.TestCase):
    def test_mantem_rotulo_na_mesma_caixa(self) -> None:
        rastreador = RastreadorRotulos()
        resultado = rastreador.atualizar([((0, 0, 50, 50), "Ana")])
        self.assertEqual(resultado[0][1], "Ana")
        resultado = rastreador.atualizar([((1, 1, 50, 50), "Ana")])
        self.assertEqual(resultado[0][1], "Ana")
        self.assertEqual(rastreador.num_trilhas, 1)

    def test_suaviza_variacao_isolada(self) -> None:
        rastreador = RastreadorRotulos(janela=5)
        for rotulo in ("Ana", "Bruno", "Ana"):
            resultado = rastreador.atualizar([((0, 0, 50, 50), rotulo)])
        self.assertEqual(resultado[0][1], "Ana")

    def test_empate_usa_o_mais_recente(self) -> None:
        rastreador = RastreadorRotulos(janela=5)
        rastreador.atualizar([((0, 0, 50, 50), "Ana")])
        resultado = rastreador.atualizar([((0, 0, 50, 50), "Bruno")])
        self.assertEqual(resultado[0][1], "Bruno")

    def test_caixa_distante_cria_nova_trilha(self) -> None:
        rastreador = RastreadorRotulos()
        rastreador.atualizar([((0, 0, 50, 50), "Ana")])
        resultado = rastreador.atualizar([((500, 500, 50, 50), "Bruno")])
        self.assertEqual(rastreador.num_trilhas, 2)
        self.assertEqual(resultado[0][1], "Bruno")

    def test_esquece_trilhas_antigas(self) -> None:
        rastreador = RastreadorRotulos(esquecer_apos=1)
        rastreador.atualizar([((0, 0, 50, 50), "Ana")])
        rastreador.atualizar([])
        self.assertEqual(rastreador.num_trilhas, 1)
        rastreador.atualizar([])
        self.assertEqual(rastreador.num_trilhas, 0)

    def test_parametros_invalidos(self) -> None:
        with self.assertRaises(ValueError):
            RastreadorRotulos(janela=0)
        with self.assertRaises(ValueError):
            RastreadorRotulos(iou_min=0.0)


class TestProcessadorAssincrono(unittest.TestCase):
    def test_processa_frame(self) -> None:
        processador = ProcessadorAssincrono(lambda frame: int(frame) + 1)
        try:
            processador.enviar(np.asarray(41))
            limite = time.time() + 5.0
            while processador.resultado() is None and time.time() < limite:
                time.sleep(0.01)
            self.assertEqual(processador.resultado(), 42)
            self.assertIsNone(processador.ultimo_erro)
        finally:
            processador.fechar()

    def test_reporta_erro(self) -> None:
        def falhar(_: object) -> None:
            raise RuntimeError("falhou de propósito")

        processador = ProcessadorAssincrono(falhar)
        try:
            processador.enviar(np.asarray(1))
            limite = time.time() + 5.0
            while processador.ultimo_erro is None and time.time() < limite:
                time.sleep(0.01)
            self.assertIsInstance(processador.ultimo_erro, RuntimeError)
        finally:
            processador.fechar()


class TestDiretorios(unittest.TestCase):
    def test_listar_imagens_ignora_outros_arquivos(self) -> None:
        with tempfile.TemporaryDirectory() as pasta:
            base = Path(pasta)
            (base / "a.jpg").write_bytes(b"x")
            (base / "b.PNG").write_bytes(b"x")
            (base / "c.txt").write_bytes(b"x")
            (base / ".oculta.jpg").write_bytes(b"x")
            nomes = [arquivo.name for arquivo in listar_imagens(base)]
            self.assertEqual(nomes, ["a.jpg", "b.PNG"])

    def test_pessoas_do_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as pasta:
            base = Path(pasta)
            (base / "Ana").mkdir()
            (base / "Bruno").mkdir()
            (base / ".git").mkdir()
            self.assertEqual([p.name for p in pessoas_do_dataset(base)], ["Ana", "Bruno"])

    def test_dataset_vazio(self) -> None:
        with tempfile.TemporaryDirectory() as pasta, self.assertRaises(
            FileNotFoundError
        ):
            pessoas_do_dataset(pasta)

    def test_dataset_inexistente(self) -> None:
        with self.assertRaises(NotADirectoryError):
            pessoas_do_dataset("/nao/existe")

    def test_cache_facenet_configuravel(self) -> None:
        with tempfile.TemporaryDirectory() as pasta:
            caminho = resolver_cache_facenet(pasta)
            self.assertTrue(caminho.is_dir())

    def test_cache_facenet_por_variavel_de_ambiente(self) -> None:
        with tempfile.TemporaryDirectory() as pasta, mock.patch.dict(
            os.environ, {"KERAS_FACENET_CACHE": pasta}
        ):
            self.assertEqual(resolver_cache_facenet(None), Path(pasta))


class TestCarregarImagem(unittest.TestCase):
    def test_carrega_em_rgb(self) -> None:
        import cv2

        with tempfile.TemporaryDirectory() as pasta:
            caminho = Path(pasta) / "pixel.png"
            bgr = np.zeros((4, 4, 3), dtype=np.uint8)
            bgr[:, :] = (0, 0, 255)  # vermelho em BGR
            self.assertTrue(cv2.imwrite(str(caminho), bgr))

            imagem = carregar_imagem(caminho)
            self.assertEqual(imagem.shape, (4, 4, 3))
            np.testing.assert_array_equal(imagem[0, 0], [255, 0, 0])

    def test_arquivo_invalido(self) -> None:
        with tempfile.TemporaryDirectory() as pasta:
            caminho = Path(pasta) / "falso.jpg"
            caminho.write_text("não é imagem", encoding="utf-8")
            with self.assertRaises(ValueError):
                carregar_imagem(caminho)

    def test_arquivo_ausente(self) -> None:
        with self.assertRaises(FileNotFoundError):
            carregar_imagem("/nao/existe/foto.jpg")


if __name__ == "__main__":
    unittest.main()
