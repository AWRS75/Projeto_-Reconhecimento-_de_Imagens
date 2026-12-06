"""Funções compartilhadas da Q2: MTCNN + FaceNet, embeddings e similaridade.

Este módulo concentra a lógica que não depende da interface gráfica:

* extração de embeddings faciais (FaceNet, 512 dimensões, norma L2 = 1);
* persistência da base em ``.npz`` **sem pickle** e verificação de integridade
  por SHA-256;
* comparação por similaridade de cosseno (produto interno entre vetores
  normalizados) com rejeição por limiar e por margem;
* rastreamento simples de rostos entre frames para estabilizar os rótulos;
* processamento assíncrono para a webcam não travar durante a inferência.

Notas de segurança
------------------
- ``np.load`` é sempre chamado com ``allow_pickle=False``; um ``.npz``
  adulterado com objetos Python não é desserializado (pickle = execução
  arbitrária de código).
- A base salva é acompanhada de ``*.meta.json`` com o SHA-256 do arquivo.
  Ao carregar, o hash é conferido; uma base alterada é rejeitada.
- O cache de pesos do FaceNet pode ser configurado (``KERAS_FACENET_CACHE``
  ou ``--cache-facenet``); o pacote verifica o SHA-256 dos pesos baixados.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import queue
import sys
import threading
import uuid
from collections import Counter, deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

import numpy as np

DIR_Q2 = Path(__file__).resolve().parent
DIR_DATASET = DIR_Q2 / "dataset"
DIR_TREINO = DIR_DATASET / "treino"
DIR_TESTE = DIR_DATASET / "teste"
DIR_RESULTADOS = DIR_Q2 / "resultados"
ARQ_EMBEDDINGS = DIR_Q2 / "embeddings.npz"

EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DIMENSAO_FACENET = 512
LIMIAR_SIMILARIDADE_PADRAO = 0.6
MARGEM_AMBIGUIDADE_PADRAO = 0.05
CONFIANCA_ROSTO_PADRAO = 0.9
MARGEM_ROSTO_PADRAO = 0.15

DESCONHECIDO = "Desconhecido"
INDEFINIDO = "Indefinido"
SEM_ROSTO = "Sem rosto"

# Limites de segurança contra arquivos maliciosos/patológicos (DoS local).
# São generosos para uso normal: 50 MP cobre fotos de celular (ex.: 48 MP) e
# 64 MiB cobre com folga uma base com milhares de embeddings de 512 D.
MAX_PIXELS_IMAGEM = 50_000_000
TAMANHO_MAXIMO_IMAGEM = 25 * 1024 * 1024
TAMANHO_MAXIMO_BASE = 64 * 1024 * 1024
TAMANHO_MAXIMO_META = 1024 * 1024

# O OpenCV respeita esta variável ao decodificar; definir antes do `import cv2`
# limita o tamanho da imagem alocada por `imread`/`imdecode`.
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(MAX_PIXELS_IMAGEM))


def normalizar(vetor: Sequence[float] | np.ndarray) -> np.ndarray:
    """Normaliza um vetor para norma L2 = 1.

    Args:
        vetor: vetor 1-D (por exemplo, uma embedding de 512 dimensões).

    Returns:
        Cópia normalizada em ``float32``.

    Raises:
        ValueError: vetor vazio, com valores não finitos ou de norma zero.
    """
    array = np.asarray(vetor, dtype=np.float32).ravel()
    if array.size == 0:
        raise ValueError("Vetor vazio não pode ser normalizado.")
    if not np.all(np.isfinite(array)):
        raise ValueError("Vetor contém valores não finitos (NaN/inf).")
    norma = float(np.linalg.norm(array))
    if norma < 1e-12:
        raise ValueError("Vetor de norma zero não pode ser normalizado.")
    return array / norma


def iou_caixas(
    caixa_a: Sequence[float], caixa_b: Sequence[float]
) -> float:
    """IoU entre caixas ``(x, y, largura, altura)`` usadas pelo MTCNN.

    Equivalente ao IoU da Q1, mas no formato ``xywh`` do MTCNN. Caixas
    inválidas retornam 0.0 (o rastreador não deve derrubar a aplicação).
    """
    try:
        ax, ay, aw, ah = (float(v) for v in caixa_a)
        bx, by, bw, bh = (float(v) for v in caixa_b)
    except (TypeError, ValueError):
        return 0.0
    if not all(math.isfinite(v) for v in (ax, ay, aw, ah, bx, by, bw, bh)):
        return 0.0
    if min(aw, ah, bw, bh) <= 0:
        return 0.0

    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0

    interseccao = (x2 - x1) * (y2 - y1)
    uniao = aw * ah + bw * bh - interseccao
    return float(interseccao / uniao) if uniao > 0 else 0.0


def recortar_rosto(
    imagem_rgb: np.ndarray,
    caixa_xywh: Sequence[int],
    margem: float = MARGEM_ROSTO_PADRAO,
) -> np.ndarray:
    """Recorta o rosto com margem, mantendo o recorte dentro da imagem.

    Args:
        imagem_rgb: imagem ``(altura, largura, 3)`` em RGB.
        caixa_xywh: ``(x, y, largura, altura)`` retornada pelo MTCNN.
        margem: fração do maior lado adicionada em volta da caixa.

    Returns:
        Recorte RGB não vazio.

    Raises:
        ValueError: imagem ou caixa inválidas, ou recorte vazio.
    """
    if imagem_rgb is None or imagem_rgb.ndim != 3 or imagem_rgb.shape[2] != 3:
        raise ValueError("imagem_rgb deve ter 3 canais.")
    if len(caixa_xywh) != 4:
        raise ValueError("caixa_xywh deve ter 4 valores (x, y, largura, altura).")
    if not 0.0 <= float(margem) <= 1.0:
        raise ValueError("margem deve estar em [0, 1].")

    x, y, largura, altura = (round(float(v)) for v in caixa_xywh)
    if largura <= 0 or altura <= 0:
        raise ValueError("Caixa com largura/altura não positiva.")

    expandir = round(float(margem) * max(largura, altura))
    altura_img, largura_img = imagem_rgb.shape[:2]
    x1 = max(0, x - expandir)
    y1 = max(0, y - expandir)
    x2 = min(largura_img, x + largura + expandir)
    y2 = min(altura_img, y + altura + expandir)

    recorte = imagem_rgb[y1:y2, x1:x2]
    if recorte.size == 0:
        raise ValueError("Recorte de rosto vazio (caixa fora da imagem?).")
    return recorte


def selecionar_maior_rosto(deteccoes: Sequence[dict]) -> dict | None:
    """Retorna a detecção com maior área (evita cadastrar pessoas ao fundo)."""
    validas = [d for d in deteccoes if _caixa_valida(d.get("box"))]
    if not validas:
        return None
    return max(validas, key=lambda d: float(d["box"][2]) * float(d["box"][3]))


def _caixa_valida(caixa: object) -> bool:
    if not isinstance(caixa, (list, tuple)) or len(caixa) != 4:
        return False
    try:
        x, y, w, h = (float(v) for v in caixa)
    except (TypeError, ValueError):
        return False
    return w > 0 and h > 0 and all(np.isfinite([x, y, w, h]))


def carregar_imagem(caminho: str | Path) -> np.ndarray:
    """Lê uma imagem do disco e devolve em RGB.

    Raises:
        FileNotFoundError: arquivo inexistente ou ilegível.
        ValueError: arquivo não é uma imagem válida.
    """
    import cv2

    caminho = Path(caminho)
    if not caminho.is_file():
        raise FileNotFoundError(f"Imagem não encontrada: {caminho}")
    imagem = cv2.imread(str(caminho))
    if imagem is None:
        raise ValueError(f"Arquivo não é uma imagem válida: {caminho}")
    if imagem.size == 0:
        raise ValueError(f"Imagem vazia: {caminho}")
    return cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)


def listar_imagens(diretorio: str | Path) -> list[Path]:
    """Lista imagens (não recursivo) em ordem determinística."""
    diretorio = Path(diretorio)
    if not diretorio.is_dir():
        raise NotADirectoryError(f"Diretório não encontrado: {diretorio}")
    return sorted(
        arquivo
        for arquivo in diretorio.iterdir()
        if arquivo.is_file()
        and not arquivo.name.startswith(".")
        and arquivo.suffix.lower() in EXTENSOES_IMAGEM
    )


def pessoas_do_dataset(diretorio: str | Path) -> list[Path]:
    """Retorna as subpastas (uma por pessoa), ignorando pastas ocultas."""
    diretorio = Path(diretorio)
    if not diretorio.is_dir():
        raise NotADirectoryError(_mensagem_dataset(diretorio))
    pessoas = sorted(
        pasta
        for pasta in diretorio.iterdir()
        if pasta.is_dir() and not pasta.name.startswith(".")
    )
    if not pessoas:
        raise FileNotFoundError(_mensagem_dataset(diretorio))
    return pessoas


def _mensagem_dataset(diretorio: Path) -> str:
    return (
        f"Nenhuma pessoa encontrada em '{diretorio}'. Crie uma subpasta por "
        "pessoa e coloque de 3 a 10 fotos do rosto em cada uma, por exemplo:\n"
        f"  {diretorio}/Ana/foto1.jpg\n"
        f"  {diretorio}/Ana/foto2.jpg"
    )


def _sha256_arquivo(caminho: Path) -> str:
    digest = hashlib.sha256()
    with caminho.open("rb") as arquivo:
        for bloco in iter(lambda: arquivo.read(1024 * 1024), b""):
            digest.update(bloco)
    return digest.hexdigest()


@dataclass(frozen=True, eq=False)
class BaseFaces:
    """Base de embeddings faciais (uma linha por pessoa/centroide).

    Attributes:
        nomes: nomes das pessoas, únicos e ordenados.
        centroides: matriz ``(P, D)`` com a média normalizada das embeddings
            de cada pessoa.
        embeddings: matriz ``(N, D)`` com todas as amostras normalizadas.
        rotulos: nomes associados a cada linha de ``embeddings``.
        contagens: quantidade de amostras por pessoa.
        metadados: conteúdo do ``*.meta.json`` (hash, data, modelo etc.).
    """

    nomes: tuple[str, ...]
    centroides: np.ndarray
    embeddings: np.ndarray
    rotulos: tuple[str, ...]
    contagens: tuple[int, ...]
    metadados: dict = field(default_factory=dict, compare=False)

    @property
    def dimensao(self) -> int:
        return int(self.embeddings.shape[1]) if self.embeddings.ndim == 2 else 0

    @property
    def total_amostras(self) -> int:
        return int(self.embeddings.shape[0])

    def validar(self) -> None:
        """Verifica consistência interna; levanta ``ValueError`` se inválida."""
        if not self.nomes:
            raise ValueError("Base de faces vazia (nenhuma pessoa).")
        if len(set(self.nomes)) != len(self.nomes):
            raise ValueError("A base contém nomes duplicados.")
        if any(not nome.strip() for nome in self.nomes):
            raise ValueError("A base contém nomes vazios.")

        if self.embeddings.ndim != 2 or self.centroides.ndim != 2:
            raise ValueError("embeddings e centroides devem ser matrizes 2-D.")
        if self.embeddings.shape[1] != self.centroides.shape[1]:
            raise ValueError(
                "Dimensões incompatíveis entre embeddings e centroides: "
                f"{self.embeddings.shape} vs {self.centroides.shape}."
            )
        if self.centroides.shape[0] != len(self.nomes):
            raise ValueError(
                "centroides deve ter uma linha por pessoa "
                f"({len(self.nomes)}), recebido {self.centroides.shape[0]}."
            )
        if len(self.rotulos) != self.embeddings.shape[0]:
            raise ValueError(
                "rotulos deve ter o mesmo tamanho de embeddings "
                f"({len(self.rotulos)} vs {self.embeddings.shape[0]})."
            )
        if len(self.contagens) != len(self.nomes):
            raise ValueError("contagens deve ter um valor por pessoa.")
        if sum(self.contagens) != len(self.rotulos):
            raise ValueError("A soma das contagens não bate com o total de amostras.")
        if set(self.rotulos) != set(self.nomes):
            raise ValueError("Há rótulos sem pessoa correspondente (ou vice-versa).")
        if not np.all(np.isfinite(self.embeddings)) or not np.all(
            np.isfinite(self.centroides)
        ):
            raise ValueError("A base contém valores não finitos.")

        for nome, contagem in zip(self.nomes, self.contagens):
            if int(contagem) != self.rotulos.count(nome):
                raise ValueError(
                    f"Contagem inconsistente para '{nome}': {contagem} vs "
                    f"{self.rotulos.count(nome)}."
                )
            if contagem <= 0:
                raise ValueError(f"'{nome}' não possui amostras.")

        normas_emb = np.linalg.norm(self.embeddings, axis=1)
        normas_cent = np.linalg.norm(self.centroides, axis=1)
        if not np.allclose(normas_emb, 1.0, atol=1e-3) or not np.allclose(
            normas_cent, 1.0, atol=1e-3
        ):
            raise ValueError(
                "Embeddings/centroides devem ter norma L2 = 1 "
                "(arquivo corrompido ou gerado por outra versão)."
            )

        esperado = calcular_centroides(
            self.embeddings, self.rotulos, self.nomes
        )
        if not np.allclose(esperado, self.centroides, atol=1e-3):
            raise ValueError(
                "Centroides inconsistentes com as embeddings: o arquivo pode "
                "estar corrompido ou ter sido adulterado."
            )

    def metadados_resumidos(self) -> dict:
        return {
            "pessoas": list(self.nomes),
            "contagens": [int(c) for c in self.contagens],
            "dimensao": self.dimensao,
            "total_amostras": self.total_amostras,
        }

    def salvar(
        self,
        caminho: str | Path = ARQ_EMBEDDINGS,
        metadados: dict | None = None,
    ) -> Path:
        """Salva a base em ``.npz`` (sem pickle) + ``*.meta.json`` com hash.

        A escrita é atômica (arquivo temporário + ``os.replace``), evitando
        uma base truncada se o processo for interrompido.
        """
        self.validar()
        caminho = Path(caminho)
        caminho.parent.mkdir(parents=True, exist_ok=True)
        temporario = caminho.with_name(caminho.name + ".tmp.npz")

        np.savez_compressed(
            temporario,
            nomes=np.asarray(self.nomes, dtype=str),
            centroides=np.asarray(self.centroides, dtype=np.float32),
            embeddings=np.asarray(self.embeddings, dtype=np.float32),
            rotulos=np.asarray(self.rotulos, dtype=str),
            contagens=np.asarray(self.contagens, dtype=np.int32),
        )
        os.replace(temporario, caminho)

        meta = self.metadados_resumidos()
        meta.update(
            {
                "sha256": _sha256_arquivo(caminho),
                "criado_em": datetime.now(UTC).isoformat(timespec="seconds"),
            }
        )
        if metadados:
            meta.update(metadados)
        meta_path = caminho.with_suffix(".meta.json")
        meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return caminho


def calcular_centroides(
    embeddings: np.ndarray,
    rotulos: Sequence[str],
    nomes: Sequence[str],
) -> np.ndarray:
    """Média normalizada das embeddings de cada pessoa (vetor representativo)."""
    embeddings = np.asarray(embeddings, dtype=np.float32)
    rotulos = np.asarray(rotulos, dtype=str)
    centroides = []
    for nome in nomes:
        amostras = embeddings[rotulos == nome]
        if amostras.shape[0] == 0:
            raise ValueError(f"Sem amostras para '{nome}'.")
        centroides.append(normalizar(amostras.mean(axis=0)))
    return np.stack(centroides)


def carregar_base(
    caminho: str | Path = ARQ_EMBEDDINGS,
    verificar_hash: bool = True,
) -> BaseFaces:
    """Carrega a base de embeddings com validação e verificação de hash.

    Args:
        caminho: arquivo ``.npz`` gerado por :meth:`BaseFaces.salvar`.
        verificar_hash: confere o SHA-256 registrado em ``*.meta.json``.

    Raises:
        FileNotFoundError: base ausente (com instruções para gerá-la).
        ValueError: arquivo inválido, adulterado ou inconsistente.
    """
    caminho = Path(caminho)
    if not caminho.is_file():
        raise FileNotFoundError(
            f"Base de embeddings não encontrada: {caminho}. "
            "Gere-a com 'python -m q2_face_recognition.gerar_embeddings'."
        )

    meta_path = caminho.with_suffix(".meta.json")
    metadados: dict = {}
    if meta_path.is_file():
        try:
            metadados = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Metadados ilegíveis em {meta_path}: {exc}") from exc
        if not isinstance(metadados, dict):
            raise ValueError(f"Metadados inválidos em {meta_path}.")
        esperado = metadados.get("sha256")
        if (
            verificar_hash
            and esperado
            and _sha256_arquivo(caminho) != esperado
        ):
            raise ValueError(
                f"Hash SHA-256 não confere para '{caminho}'. A base pode "
                "ter sido alterada; gere novamente."
            )
    elif verificar_hash:
        print(
            f"Aviso: {meta_path.name} ausente; integridade da base não verificada.",
            file=sys.stderr,
        )

    with np.load(caminho, allow_pickle=False) as dados:
        obrigatorios = {"nomes", "centroides", "embeddings", "rotulos", "contagens"}
        faltando = obrigatorios.difference(dados.files)
        if faltando:
            raise ValueError(
                f"Arquivo de embeddings incompleto; faltam: {sorted(faltando)}."
            )
        nomes = tuple(_texto(valor) for valor in np.asarray(dados["nomes"]).ravel())
        rotulos = tuple(_texto(valor) for valor in np.asarray(dados["rotulos"]).ravel())
        centroides = np.asarray(dados["centroides"], dtype=np.float32)
        embeddings = np.asarray(dados["embeddings"], dtype=np.float32)
        contagens = tuple(int(v) for v in np.asarray(dados["contagens"]).ravel())

    base = BaseFaces(
        nomes=nomes,
        centroides=centroides,
        embeddings=embeddings,
        rotulos=rotulos,
        contagens=contagens,
        metadados=metadados,
    )
    base.validar()
    return base


def _texto(valor: object) -> str:
    return valor.decode("utf-8") if isinstance(valor, bytes) else str(valor)


@dataclass(frozen=True)
class Previsao:
    """Resultado da comparação de uma embedding com a base."""

    nome: str
    similaridade: float
    segunda_similaridade: float | None = None

    @property
    def reconhecido(self) -> bool:
        return self.nome not in (DESCONHECIDO, INDEFINIDO)


def prever(
    embedding: Sequence[float] | np.ndarray,
    base: BaseFaces,
    limiar: float = LIMIAR_SIMILARIDADE_PADRAO,
    margem: float = MARGEM_AMBIGUIDADE_PADRAO,
) -> Previsao:
    """Classifica uma embedding por similaridade de cosseno.

    A similaridade é o produto interno ``centroides @ embedding`` porque
    ambos têm norma 1 (cosseno). Duas rejeições evitam falsos positivos:

    1. similaridade abaixo de ``limiar`` -> ``Desconhecido``;
    2. diferença para o segundo colocado abaixo de ``margem`` -> ``Indefinido``.

    Args:
        embedding: vetor de consulta.
        base: base de pessoas cadastradas.
        limiar: similaridade mínima para aceitar uma pessoa (0 a 1).
        margem: diferença mínima entre o 1º e o 2º colocado.

    Raises:
        ValueError: parâmetros fora de faixa ou base sem pessoas.
    """
    if not 0.0 <= float(limiar) <= 1.0:
        raise ValueError("limiar deve estar em [0, 1].")
    if not 0.0 <= float(margem) <= 1.0:
        raise ValueError("margem deve estar em [0, 1].")
    if base.centroides.shape[0] == 0:
        raise ValueError("Base sem pessoas cadastradas.")

    vetor = normalizar(embedding)
    similaridades = base.centroides @ vetor
    ordem = np.argsort(-similaridades, kind="stable")
    melhor = int(ordem[0])
    similaridade = float(similaridades[melhor])
    segunda = (
        float(similaridades[int(ordem[1])]) if ordem.size > 1 else None
    )

    if similaridade < float(limiar):
        return Previsao(DESCONHECIDO, similaridade, segunda)
    if segunda is not None and (similaridade - segunda) < float(margem):
        return Previsao(INDEFINIDO, similaridade, segunda)
    return Previsao(base.nomes[melhor], similaridade, segunda)


class RastreadorRotulos:
    """Associa rostos entre frames (por IoU) e suaviza o rótulo exibido.

    Sem isso, pequenas variações de pose/iluminação fazem o rótulo piscar
    entre a pessoa correta e "Desconhecido". A suavização é a moda dos
    últimos ``janela`` rótulos de cada trilha (empate -> mais recente).
    """

    def __init__(
        self,
        janela: int = 5,
        iou_min: float = 0.3,
        esquecer_apos: int = 15,
    ) -> None:
        if janela < 1:
            raise ValueError("janela deve ser >= 1.")
        if not 0.0 < iou_min <= 1.0:
            raise ValueError("iou_min deve estar em (0, 1].")
        if esquecer_apos < 1:
            raise ValueError("esquecer_apos deve ser >= 1.")
        self.janela = int(janela)
        self.iou_min = float(iou_min)
        self.esquecer_apos = int(esquecer_apos)
        self._trilhas: dict[int, dict] = {}
        self._proximo_id = 0
        self._frame = 0

    @property
    def num_trilhas(self) -> int:
        return len(self._trilhas)

    def atualizar(
        self, itens: Sequence[tuple[tuple[int, int, int, int], str]]
    ) -> list[tuple[tuple[int, int, int, int], str]]:
        """Atualiza as trilhas e devolve ``(caixa, rótulo_suavizado)``.

        Args:
            itens: lista de ``(caixa_xywh, rótulo)`` do frame atual.
        """
        self._frame += 1
        itens = list(itens)
        if not itens:
            self._podar()
            return []

        ids = list(self._trilhas)
        pares: list[tuple[float, int, int]] = []
        for indice_item, (caixa, _) in enumerate(itens):
            for id_trilha in ids:
                iou = iou_caixas(caixa, self._trilhas[id_trilha]["caixa"])
                if iou >= self.iou_min:
                    pares.append((iou, indice_item, id_trilha))
        pares.sort(key=lambda par: (-par[0], par[1], par[2]))

        associacao: dict[int, int] = {}
        trilhas_usadas: set[int] = set()
        for _, indice_item, id_trilha in pares:
            if indice_item in associacao or id_trilha in trilhas_usadas:
                continue
            associacao[indice_item] = id_trilha
            trilhas_usadas.add(id_trilha)

        resultados: list[tuple[tuple[int, int, int, int], str]] = []
        for indice_item, (caixa, rotulo) in enumerate(itens):
            id_trilha = associacao.get(indice_item)
            if id_trilha is None:
                id_trilha = self._proximo_id
                self._proximo_id += 1
                self._trilhas[id_trilha] = {
                    "caixa": tuple(caixa),
                    "rotulos": deque(maxlen=self.janela),
                    "visto": self._frame,
                }
            trilha = self._trilhas[id_trilha]
            trilha["caixa"] = tuple(caixa)
            trilha["visto"] = self._frame
            trilha["rotulos"].append(rotulo)
            resultados.append((trilha["caixa"], _rotulo_dominante(trilha["rotulos"])))

        self._podar()
        return resultados

    def _podar(self) -> None:
        obsoletas = [
            id_trilha
            for id_trilha, trilha in self._trilhas.items()
            if self._frame - int(trilha["visto"]) > self.esquecer_apos
        ]
        for id_trilha in obsoletas:
            del self._trilhas[id_trilha]


def _rotulo_dominante(rotulos: Iterable[str]) -> str:
    """Moda dos rótulos; em caso de empate, o mais recente."""
    lista = list(rotulos)
    if not lista:
        return DESCONHECIDO
    contagem = Counter(lista)
    maximo = max(contagem.values())
    candidatos = [rotulo for rotulo in lista if contagem[rotulo] == maximo]
    return candidatos[-1]


def resolver_cache_facenet(cache: str | Path | None = None) -> Path:
    """Resolve um diretório de cache gravável para os pesos do FaceNet.

    Usa ``--cache-facenet``, ``KERAS_FACENET_CACHE`` ou ``~/.keras-facenet``.
    Se o local padrão não for gravável (ex.: home somente leitura), cai para
    ``q2_face_recognition/.cache/keras-facenet``.
    """
    bruto = cache or os.environ.get("KERAS_FACENET_CACHE") or "~/.keras-facenet"
    candidato = Path(bruto).expanduser()
    try:
        candidato.mkdir(parents=True, exist_ok=True)
        return candidato
    except OSError:
        alternativo = DIR_Q2 / ".cache" / "keras-facenet"
        alternativo.mkdir(parents=True, exist_ok=True)
        print(
            f"Aviso: sem permissão de escrita em '{candidato}'; usando "
            f"'{alternativo}'.",
            file=sys.stderr,
        )
        return alternativo


class ExtratorFaces:
    """Carrega MTCNN + FaceNet uma única vez e extrai embeddings normalizadas.

    A importação do TensorFlow é feita dentro do construtor para que os
    testes e os utilitários (``--help``) não paguem o custo de importação.
    """

    def __init__(
        self,
        cache_facenet: str | Path | None = None,
        confianca_minima: float = CONFIANCA_ROSTO_PADRAO,
    ) -> None:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        try:
            from keras_facenet import FaceNet
            from mtcnn import MTCNN
        except ImportError as exc:  # pragma: no cover - depende do ambiente
            raise RuntimeError(
                "Dependências ausentes. Ative o virtualenv e rode "
                "'pip install -r requirements.txt'."
            ) from exc

        self.confianca_minima = float(confianca_minima)
        self.cache = resolver_cache_facenet(cache_facenet)
        self._mtcnn = MTCNN()
        self._facenet = FaceNet(cache_folder=str(self.cache))

    def detectar(self, imagem_rgb: np.ndarray) -> list[dict]:
        """Detecta rostos e retorna as caixas ``(x, y, largura, altura)``."""
        if imagem_rgb is None or imagem_rgb.ndim != 3 or imagem_rgb.shape[2] != 3:
            raise ValueError("imagem_rgb deve ser uma imagem RGB com 3 canais.")
        return list(self._mtcnn.detect_faces(imagem_rgb))

    def rostos_confiaveis(self, imagem_rgb: np.ndarray) -> list[dict]:
        """Detecções com confiança >= ``confianca_minima``."""
        return [
            deteccao
            for deteccao in self.detectar(imagem_rgb)
            if float(deteccao.get("confidence", 0.0)) >= self.confianca_minima
            and _caixa_valida(deteccao.get("box"))
        ]

    def embedding(self, recorte_rgb: np.ndarray) -> np.ndarray:
        """Calcula a embedding normalizada de um recorte de rosto RGB."""
        if recorte_rgb is None or recorte_rgb.size == 0:
            raise ValueError("Recorte de rosto vazio.")
        vetores = self._facenet.embeddings([recorte_rgb])
        return normalizar(vetores[0])


class ProcessadorAssincrono:
    """Executa uma função em thread separada, mantendo só o frame mais novo.

    A webcam continua fluida (~30 FPS) enquanto MTCNN + FaceNet processam
    em segundo plano (~2 a 5 FPS). Frames antigos são descartados.
    """

    def __init__(self, funcao: Callable[[np.ndarray], object]) -> None:
        self._funcao = funcao
        self._fila: queue.Queue = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._resultado: object | None = None
        self._erro: BaseException | None = None
        self._parar = threading.Event()
        self._thread = threading.Thread(
            target=self._laco, name="inferencia-facial", daemon=True
        )
        self._thread.start()

    def enviar(self, frame: np.ndarray) -> None:
        """Enfileira o frame mais recente, descartando o anterior se necessário."""
        if self._parar.is_set():
            return
        try:
            self._fila.put_nowait(frame)
        except queue.Full:
            try:
                self._fila.get_nowait()
            except queue.Empty:
                pass
            try:
                self._fila.put_nowait(frame)
            except queue.Full:
                pass

    def resultado(self) -> object | None:
        """Último resultado disponível (ou ``None``)."""
        with self._lock:
            return self._resultado

    @property
    def ultimo_erro(self) -> BaseException | None:
        with self._lock:
            return self._erro

    def fechar(self) -> None:
        """Encerra a thread de forma ordenada (idempotente)."""
        if self._parar.is_set():
            return
        self._parar.set()
        try:
            self._fila.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=5.0)

    def _laco(self) -> None:
        while not self._parar.is_set():
            try:
                frame = self._fila.get(timeout=0.5)
            except queue.Empty:
                continue
            if frame is None:
                break
            try:
                resultado = self._funcao(frame)
            except BaseException as exc:  # noqa: BLE001 - reportado ao usuário
                with self._lock:
                    self._erro = exc
                continue
            with self._lock:
                self._resultado = resultado

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.fechar()
