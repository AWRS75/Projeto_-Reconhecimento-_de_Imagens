"""Gera a base de embeddings faciais a partir de ``dataset/treino`` (Q2).

Layout esperado::

    q2_face_recognition/dataset/treino/
        Ana/            # 3 a 10 fotos do rosto de Ana
            foto1.jpg
            foto2.jpg
        Bruno/
            foto1.jpg
            ...

Para cada foto o MTCNN localiza o maior rosto; o FaceNet (InceptionResNetV1,
512 dimensões) gera uma embedding normalizada. A base final guarda todas as
amostras e o **centroide** (média normalizada) de cada pessoa, que é o que o
reconhecimento compara por similaridade de cosseno.

Uso::

    python -m q2_face_recognition.gerar_embeddings
    python -m q2_face_recognition.gerar_embeddings --aumento-flip
    python -m q2_face_recognition.gerar_embeddings --treino outra_pasta --saida base.npz

Privacidade: use apenas fotos de pessoas que consentiram com o cadastro.
As imagens ficam apenas no disco local.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

try:  # execução como módulo (python -m q2_face_recognition...)
    from .comum import (
        ARQ_EMBEDDINGS,
        CONFIANCA_ROSTO_PADRAO,
        DIMENSAO_FACENET,
        DIR_TREINO,
        BaseFaces,
        ExtratorFaces,
        calcular_centroides,
        carregar_imagem,
        listar_imagens,
        pessoas_do_dataset,
        recortar_rosto,
        selecionar_maior_rosto,
    )
except ImportError:  # execução direta: python q2_face_recognition/gerar_embeddings.py
    from comum import (  # type: ignore[no-redef]
        ARQ_EMBEDDINGS,
        CONFIANCA_ROSTO_PADRAO,
        DIMENSAO_FACENET,
        DIR_TREINO,
        BaseFaces,
        ExtratorFaces,
        calcular_centroides,
        carregar_imagem,
        listar_imagens,
        pessoas_do_dataset,
        recortar_rosto,
        selecionar_maior_rosto,
    )


def _coletar_amostras(
    extrator: ExtratorFaces,
    diretorio: Path,
    min_imagens: int,
    aumento_flip: bool,
    margem_rosto: float,
) -> tuple[dict[str, list[np.ndarray]], dict[str, int]]:
    """Extrai embeddings por pessoa.

    Returns:
        ``(amostras_por_pessoa, imagens_usadas_por_pessoa)``.
    """
    amostras: dict[str, list[np.ndarray]] = {}
    imagens_usadas: dict[str, int] = {}

    for pasta in pessoas_do_dataset(diretorio):
        nome = pasta.name
        arquivos = listar_imagens(pasta)
        if not arquivos:
            print(f"Aviso: '{nome}' não tem imagens; ignorando.", file=sys.stderr)
            continue

        vetores: list[np.ndarray] = []
        usadas = 0
        descartadas = 0
        for caminho in arquivos:
            try:
                imagem = carregar_imagem(caminho)
            except (FileNotFoundError, ValueError) as exc:
                print(f"Aviso: {exc}", file=sys.stderr)
                descartadas += 1
                continue

            deteccoes = extrator.rostos_confiaveis(imagem)
            rosto = selecionar_maior_rosto(deteccoes)
            if rosto is None:
                print(
                    f"Aviso: nenhum rosto confiável em '{caminho.name}' "
                    f"({nome}); ignorando.",
                    file=sys.stderr,
                )
                descartadas += 1
                continue
            if len(deteccoes) > 1:
                print(
                    f"Aviso: {len(deteccoes)} rostos em '{caminho.name}' "
                    f"({nome}); usando o maior.",
                    file=sys.stderr,
                )

            try:
                recorte = recortar_rosto(imagem, rosto["box"], margem_rosto)
                vetores.append(extrator.embedding(recorte))
                if aumento_flip:
                    espelhado = np.ascontiguousarray(recorte[:, ::-1])
                    vetores.append(extrator.embedding(espelhado))
                usadas += 1
            except ValueError as exc:
                print(f"Aviso: {caminho.name}: {exc}", file=sys.stderr)
                descartadas += 1

        if usadas < min_imagens:
            print(
                f"Aviso: '{nome}' tem {usadas} imagem(ns) utilizável(is), "
                f"abaixo do mínimo de {min_imagens}; ignorando. "
                "Use fotos nítidas, frontais e com o rosto bem iluminado.",
                file=sys.stderr,
            )
            continue

        amostras[nome] = vetores
        imagens_usadas[nome] = usadas
        print(
            f"  {nome:<20} {usadas:3d} imagem(ns) -> {len(vetores):3d} amostra(s)"
            + (f"  ({descartadas} descartada(s))" if descartadas else "")
        )

    return amostras, imagens_usadas


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gera embeddings faciais (MTCNN + FaceNet) da pasta de treino.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--treino", default=str(DIR_TREINO), help="pasta com uma subpasta por pessoa")
    parser.add_argument("--saida", default=str(ARQ_EMBEDDINGS), help="arquivo .npz de saída")
    parser.add_argument(
        "--min-imagens",
        type=int,
        default=2,
        help="mínimo de imagens utilizáveis por pessoa",
    )
    parser.add_argument(
        "--aumento-flip",
        action="store_true",
        help="adiciona a versão espelhada de cada rosto como amostra extra",
    )
    parser.add_argument(
        "--margem-rosto",
        type=float,
        default=0.15,
        help="margem (fração do lado) ao recortar o rosto",
    )
    parser.add_argument(
        "--confianca-rosto",
        type=float,
        default=CONFIANCA_ROSTO_PADRAO,
        help="confiança mínima do MTCNN",
    )
    parser.add_argument(
        "--cache-facenet",
        default=None,
        help="pasta de cache dos pesos do FaceNet (padrão: ~/.keras-facenet)",
    )
    args = parser.parse_args(argv)

    if args.min_imagens < 1:
        parser.error("--min-imagens deve ser >= 1.")
    if not 0.0 < args.margem_rosto <= 1.0:
        parser.error("--margem-rosto deve estar em (0, 1].")
    if not 0.0 < args.confianca_rosto <= 1.0:
        parser.error("--confianca-rosto deve estar em (0, 1].")

    diretorio = Path(args.treino).expanduser()
    try:
        pessoas = pessoas_do_dataset(diretorio)
    except (NotADirectoryError, FileNotFoundError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 2

    print(f"Pessoas encontradas: {', '.join(p.name for p in pessoas)}")
    print("Carregando MTCNN e FaceNet...")
    inicio = time.perf_counter()
    try:
        extrator = ExtratorFaces(
            cache_facenet=args.cache_facenet,
            confianca_minima=args.confianca_rosto,
        )
    except (RuntimeError, OSError) as exc:
        print(f"Erro ao carregar os modelos: {exc}", file=sys.stderr)
        return 1

    print("Extraindo embeddings (pode levar alguns segundos por foto)...")
    amostras, imagens_usadas = _coletar_amostras(
        extrator,
        diretorio,
        args.min_imagens,
        args.aumento_flip,
        args.margem_rosto,
    )
    if not amostras:
        print(
            "Erro: nenhuma pessoa com amostras suficientes. Nada foi salvo.",
            file=sys.stderr,
        )
        return 2

    nomes = sorted(amostras)
    embeddings = np.stack(
        [vetor for nome in nomes for vetor in amostras[nome]], axis=0
    ).astype(np.float32)
    rotulos = tuple(nome for nome in nomes for _ in amostras[nome])
    contagens = tuple(len(amostras[nome]) for nome in nomes)
    centroides = calcular_centroides(embeddings, rotulos, nomes)

    base = BaseFaces(
        nomes=tuple(nomes),
        centroides=centroides,
        embeddings=embeddings,
        rotulos=rotulos,
        contagens=contagens,
    )
    caminho = base.salvar(
        args.saida,
        metadados={
            "modelo": "keras-facenet (InceptionResNetV1, 20180402-114759)",
            "dimensao": DIMENSAO_FACENET,
            "limiar_deteccao_mtcnn": args.confianca_rosto,
            "margem_rosto": args.margem_rosto,
            "aumento_flip": bool(args.aumento_flip),
            "imagens_usadas": imagens_usadas,
            "diretorio_treino": str(diretorio),
        },
    )

    duracao = time.perf_counter() - inicio
    total = int(embeddings.shape[0])
    print("\nResumo:")
    print(f"  Pessoas cadastradas : {len(nomes)}")
    print(f"  Amostras totais     : {total}")
    print(f"  Dimensão            : {embeddings.shape[1]}")
    print(f"  Tempo               : {duracao:.1f}s")
    print(f"  Base salva em       : {caminho}")
    print(f"  Metadados/hash      : {caminho.with_suffix('.meta.json')}")
    if len(nomes) == 1:
        print(
            "Aviso: apenas uma pessoa cadastrada; cadastre mais pessoas para "
            "testar a rejeição de desconhecidos com margem de ambiguidade.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
