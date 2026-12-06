"""Avalia o reconhecimento facial no conjunto de teste (Q2).

Layout esperado::

    q2_face_recognition/dataset/teste/
        Ana/      # fotos de Ana que NÃO foram usadas no treino
        Bruno/

Para cada imagem, o maior rosto é detectado (MTCNN), vira uma embedding
(FaceNet) e é comparado com os centroides da base. O relatório traz acurácia,
precisão/recall/F1 por pessoa, matriz de confusão e a similaridade média dos
acertos versus erros.

Uso::

    python -m q2_face_recognition.avaliacao_facial
    python -m q2_face_recognition.avaliacao_facial --limiar 0.7 --sem-figura

A matriz de confusão e o JSON são salvos em ``q2_face_recognition/resultados``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

try:
    from .comum import (
        ARQ_EMBEDDINGS,
        CONFIANCA_ROSTO_PADRAO,
        DESCONHECIDO,
        DIR_Q2,
        DIR_RESULTADOS,
        DIR_TESTE,
        INDEFINIDO,
        LIMIAR_SIMILARIDADE_PADRAO,
        MARGEM_AMBIGUIDADE_PADRAO,
        SEM_ROSTO,
        BaseFaces,
        ExtratorFaces,
        carregar_base,
        carregar_imagem,
        listar_imagens,
        pessoas_do_dataset,
        prever,
        recortar_rosto,
        selecionar_maior_rosto,
    )
except ImportError:  # execução direta
    from comum import (  # type: ignore[no-redef]
        ARQ_EMBEDDINGS,
        CONFIANCA_ROSTO_PADRAO,
        DESCONHECIDO,
        DIR_Q2,
        DIR_RESULTADOS,
        DIR_TESTE,
        INDEFINIDO,
        LIMIAR_SIMILARIDADE_PADRAO,
        MARGEM_AMBIGUIDADE_PADRAO,
        SEM_ROSTO,
        BaseFaces,
        ExtratorFaces,
        carregar_base,
        carregar_imagem,
        listar_imagens,
        pessoas_do_dataset,
        prever,
        recortar_rosto,
        selecionar_maior_rosto,
    )


def avaliar(
    extrator: ExtratorFaces,
    base: BaseFaces,
    diretorio_teste: Path,
    limiar: float,
    margem: float,
) -> dict:
    """Executa a avaliação e devolve um dicionário com métricas e detalhes."""
    y_true: list[str] = []
    y_pred: list[str] = []
    similaridades: list[float | None] = []
    detalhes: list[dict] = []
    ignoradas = 0

    for pasta in pessoas_do_dataset(diretorio_teste):
        esperado = pasta.name
        if esperado not in base.nomes:
            print(
                f"Aviso: '{esperado}' não está cadastrada na base; pasta "
                "ignorada (cadastre-a antes de avaliar).",
                file=sys.stderr,
            )
            continue

        for caminho in listar_imagens(pasta):
            try:
                imagem = carregar_imagem(caminho)
            except (FileNotFoundError, ValueError) as exc:
                print(f"Aviso: {exc}; ignorando.", file=sys.stderr)
                ignoradas += 1
                continue

            deteccoes = extrator.rostos_confiaveis(imagem)
            rosto = selecionar_maior_rosto(deteccoes)
            if rosto is None:
                previsto = SEM_ROSTO
                similaridade = None
            else:
                try:
                    recorte = recortar_rosto(imagem, rosto["box"])
                    previsao = prever(
                        extrator.embedding(recorte), base, limiar, margem
                    )
                    previsto = previsao.nome
                    similaridade = previsao.similaridade
                except ValueError as exc:
                    print(f"Aviso: {caminho.name}: {exc}; ignorando.", file=sys.stderr)
                    ignoradas += 1
                    continue

            y_true.append(esperado)
            y_pred.append(previsto)
            similaridades.append(similaridade)
            acertou = previsto == esperado
            detalhes.append(
                {
                    "arquivo": str(caminho),
                    "esperado": esperado,
                    "previsto": previsto,
                    "similaridade": None if similaridade is None else round(float(similaridade), 4),
                    "acertou": acertou,
                }
            )
            marca = "OK  " if acertou else "ERRO"
            valor = "  n/d" if similaridade is None else f"{similaridade:6.3f}"
            print(f"  [{marca}] {esperado:<15} -> {previsto:<15} sim={valor}  {caminho.name}")

    if not y_true:
        raise ValueError(
            "Nenhuma imagem de teste válida foi encontrada. Verifique o "
            "layout de 'dataset/teste/<pessoa>/*.jpg'."
        )

    try:
        from sklearn.metrics import classification_report, confusion_matrix
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "scikit-learn é necessário para a avaliação: "
            "'pip install scikit-learn'."
        ) from exc

    extras = [
        status
        for status in (DESCONHECIDO, INDEFINIDO, SEM_ROSTO)
        if status in set(y_true) | set(y_pred)
    ]
    labels = list(base.nomes) + extras

    matriz = confusion_matrix(y_true, y_pred, labels=labels)
    relatorio = classification_report(
        y_true, y_pred, labels=labels, zero_division=0, digits=3
    )
    acertos = sum(1 for real, previsto in zip(y_true, y_pred) if real == previsto)
    acuracia = acertos / len(y_true)

    sim_corretos = [
        s for s, detalhe in zip(similaridades, detalhes) if s is not None and detalhe["acertou"]
    ]
    sim_errados = [
        s for s, detalhe in zip(similaridades, detalhes) if s is not None and not detalhe["acertou"]
    ]

    return {
        "acuracia": round(acuracia, 4),
        "total_imagens": len(y_true),
        "ignoradas": ignoradas,
        "labels": labels,
        "matriz_confusao": matriz.tolist(),
        "relatorio": relatorio,
        "similaridade_media_acertos": round(float(np.mean(sim_corretos)), 4) if sim_corretos else None,
        "similaridade_media_erros": round(float(np.mean(sim_errados)), 4) if sim_errados else None,
        "por_pessoa": {
            nome: {
                "total": int(sum(1 for real in y_true if real == nome)),
                "acertos": int(
                    sum(
                        1
                        for real, previsto in zip(y_true, y_pred)
                        if real == nome and previsto == nome
                    )
                ),
            }
            for nome in base.nomes
            if any(real == nome for real in y_true)
        },
        "parametros": {
            "limiar_similaridade": limiar,
            "margem_ambiguidade": margem,
        },
        "base": base.metadados_resumidos(),
        "detalhes": detalhes,
    }


def salvar_matriz_confusao(
    matriz: np.ndarray, labels: Sequence[str], caminho: Path
) -> Path:
    """Gera um PNG da matriz de confusão (backend Agg, sem precisar de display)."""
    os.environ.setdefault("MPLCONFIGDIR", str(DIR_Q2 / ".cache" / "matplotlib"))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "matplotlib é necessário para gerar a figura: "
            "'pip install matplotlib'."
        ) from exc

    caminho.parent.mkdir(parents=True, exist_ok=True)
    tamanho = max(5.5, len(labels) * 0.9)
    figura, eixo = plt.subplots(figsize=(tamanho, tamanho * 0.85))
    imagem = eixo.imshow(matriz, cmap="Blues")

    eixo.set_xticks(range(len(labels)), labels=list(labels), rotation=45, ha="right")
    eixo.set_yticks(range(len(labels)), labels=list(labels))
    eixo.set_xlabel("Previsto")
    eixo.set_ylabel("Real")
    eixo.set_title("Matriz de confusão — reconhecimento facial")

    maximo = int(matriz.max()) if matriz.size else 0
    for linha in range(matriz.shape[0]):
        for coluna in range(matriz.shape[1]):
            valor = int(matriz[linha, coluna])
            if valor:
                cor = "white" if valor > maximo / 2 else "black"
                eixo.text(coluna, linha, str(valor), ha="center", va="center", color=cor)

    figura.colorbar(imagem, ax=eixo, fraction=0.046, pad=0.04)
    figura.tight_layout()
    figura.savefig(caminho, dpi=150)
    plt.close(figura)
    return caminho


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Avalia o reconhecimento facial no conjunto de teste.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--teste", default=str(DIR_TESTE), help="pasta com uma subpasta por pessoa")
    parser.add_argument("--embeddings", default=str(ARQ_EMBEDDINGS), help="base .npz gerada")
    parser.add_argument(
        "--limiar",
        type=float,
        default=LIMIAR_SIMILARIDADE_PADRAO,
        help="similaridade mínima de cosseno",
    )
    parser.add_argument(
        "--margem",
        type=float,
        default=MARGEM_AMBIGUIDADE_PADRAO,
        help="margem mínima para o 2º colocado",
    )
    parser.add_argument(
        "--confianca-rosto",
        type=float,
        default=CONFIANCA_ROSTO_PADRAO,
        help="confiança mínima do MTCNN",
    )
    parser.add_argument("--cache-facenet", default=None, help="cache dos pesos do FaceNet")
    parser.add_argument(
        "--figura",
        default=str(DIR_RESULTADOS / "matriz_confusao.png"),
        help="PNG da matriz de confusão",
    )
    parser.add_argument(
        "--json",
        default=str(DIR_RESULTADOS / "avaliacao_facial.json"),
        help="JSON com métricas e detalhes",
    )
    parser.add_argument("--sem-figura", action="store_true", help="não gerar o PNG")
    parser.add_argument("--sem-json", action="store_true", help="não gerar o JSON")
    args = parser.parse_args(argv)

    if not 0.0 <= args.limiar <= 1.0:
        parser.error("--limiar deve estar entre 0 e 1.")
    if not 0.0 <= args.margem <= 1.0:
        parser.error("--margem deve estar entre 0 e 1.")

    try:
        base = carregar_base(args.embeddings)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 2

    diretorio = Path(args.teste).expanduser()
    try:
        pessoas_teste = pessoas_do_dataset(diretorio)
    except (NotADirectoryError, FileNotFoundError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 2

    print(
        f"Base: {len(base.nomes)} pessoa(s), {base.total_amostras} amostra(s), "
        f"dimensão {base.dimensao}"
    )
    print(f"Teste: {len(pessoas_teste)} pasta(s) em '{diretorio}'")
    print(f"Limiar de similaridade: {args.limiar:.2f} | margem: {args.margem:.2f}\n")

    try:
        extrator = ExtratorFaces(
            cache_facenet=args.cache_facenet,
            confianca_minima=args.confianca_rosto,
        )
    except (RuntimeError, OSError) as exc:
        print(f"Erro ao carregar os modelos: {exc}", file=sys.stderr)
        return 1

    try:
        resultado = avaliar(extrator, base, diretorio, args.limiar, args.margem)
    except ValueError as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 2

    print("\nRelatório por classe:")
    print(resultado["relatorio"])
    print(f"Acurácia: {resultado['acuracia'] * 100:.2f}% "
          f"({resultado['total_imagens']} imagens)")
    if resultado["ignoradas"]:
        print(f"Imagens ignoradas: {resultado['ignoradas']}")
    print(
        "Similaridade média — acertos: "
        f"{resultado['similaridade_media_acertos']} | erros: "
        f"{resultado['similaridade_media_erros']}"
    )
    print("Por pessoa:")
    for nome, dados in resultado["por_pessoa"].items():
        total = dados["total"]
        acertos = dados["acertos"]
        print(f"  {nome:<20} {acertos}/{total} ({acuracia_pct(acertos, total)})")

    if not args.sem_figura:
        try:
            caminho_figura = salvar_matriz_confusao(
                np.asarray(resultado["matriz_confusao"]),
                resultado["labels"],
                Path(args.figura),
            )
            print(f"Matriz de confusão: {caminho_figura}")
        except RuntimeError as exc:
            print(f"Aviso: {exc}", file=sys.stderr)

    if not args.sem_json:
        caminho_json = Path(args.json)
        caminho_json.parent.mkdir(parents=True, exist_ok=True)
        caminho_json.write_text(
            json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Métricas em JSON : {caminho_json}")

    return 0


def acuracia_pct(acertos: int, total: int) -> str:
    """Formata a acurácia de uma pessoa; ``total`` zero retorna ``n/d``."""
    if total <= 0:
        return "n/d"
    return f"{100.0 * acertos / total:.1f}%"


if __name__ == "__main__":
    raise SystemExit(main())
