# Análise técnica: correção, melhorias e segurança

Projeto **Reconhecimento de Imagens Usando Álgebra Linear** — Q1 (detecção de
objetos) e Q2 (reconhecimento facial).

Este documento registra o que foi auditado, o que estava errado, o que foi
corrigido, o que permanece como risco residual e como validar tudo.

---

## 1. Resumo executivo

O código original tinha **um problema crítico de funcionalidade** (os três
arquivos da Q2 estavam vazios, com 0 bytes, apesar dos commits indicarem
"Q2 completa") e vários problemas de correção e segurança na Q1.

Principais correções:

| Área | Antes | Depois |
| --- | --- | --- |
| Q2 | arquivos vazios | pipeline MTCNN + FaceNet completo, com avaliação |
| Q1 métricas | precisão enganosa, sem validação | IoU/AP validados, AP contínuo + 11 pontos, testes |
| Q1 detector | loop no nível do módulo; falha silenciosa sem câmera; sem `finally` | `main()`, lazy import, erros explícitos, liberação garantida |
| Dependências | `>=` sem pinos, lock inexistente | pinos exatos + `requirements.lock.txt` |
| Embeddings | (não existia) | `.npz` sem pickle + SHA-256 + validação de consistência |
| Segurança | sem auditoria | `bandit` + `pip-audit` + revisão manual |
| Documentação | README de 1 linha | README completo + este relatório |

Validação: **87 testes automatizados** passando, execução real da Q1 sobre um
frame e da Q2 de ponta a ponta (cadastro → reconhecimento → avaliação).

---

## 2. Como a análise foi feita

1. Leitura integral dos arquivos e do histórico Git (`git log`, `git show`,
   `git ls-tree`) — foi assim que a Q2 vazia foi descoberta.
2. Execução real no virtualenv do projeto: inferência da Q1 em imagem, extração
   de embeddings e reconhecimento da Q2 com imagens de teste públicas.
3. Medição de desempenho (FPS) e testes de casos-limite.
4. Análise estática de segurança com **Bandit 1.9.4**.
5. Auditoria de dependências com **pip-audit 2.10.1** (OSV/PyPI).
6. Testes unitários (`unittest`) escritos para cada regra corrigida.

---

## 3. Problemas de correção encontrados e corrigidos

### 3.1 Q2 — arquivos vazios (crítico)

`q2_face_recognition/gerar_embeddings.py`, `reconhecimento_webcam.py` e
`avaliacao_facial.py` estavam com **0 bytes** em todos os commits. O projeto
anunciava MTCNN + FaceNet, mas nenhuma linha existia. Foi implementado:

- `comum.py`: extração de embeddings, base segura, cosseno, rastreamento,
  processamento assíncrono.
- `gerar_embeddings.py`: cadastro a partir de `dataset/treino/<pessoa>/`.
- `reconhecimento_webcam.py`: webcam + modo imagem.
- `avaliacao_facial.py`: acurácia, matriz de confusão, JSON.

### 3.2 Q1 — `avaliacao_metricas.py`

| # | Severidade | Problema | Correção |
| --- | --- | --- | --- |
| 1 | Alta | A "precisão" retornada era a da **última** detecção (menor confiança), não a do limiar avaliado. Em um exemplo com 1 falso positivo ao final, o valor reportado cai para 0,67 mesmo com precisão 1,0 até recall 1,0. | Precisão/recall/F1 calculados no ponto de operação (`score_thresh`), com `tp/fp/fn` explícitos. Também é reportado o melhor F1 e seu limiar. |
| 2 | Alta | Nenhuma validação: `pred_scores` com tamanho diferente de `pred_boxes` causava `IndexError` ou resultado silenciosamente errado; caixas invertidas geravam IoU 0 sem aviso. | Validação de formato, finitude e ordem das coordenadas; erros claros com `ValueError`. |
| 3 | Média | AP calculado só com 11 pontos (VOC2007), impreciso e diferente do protocolo atual (VOC2010+/COCO). | AP contínuo (envelope de precisão) como principal, mantendo `ap_11` para comparação. |
| 4 | Média | Casos-limite (sem GT, sem previsões, ambos vazios) não eram tratados/documentados. | Comportamento definido e documentado; `total_gt`, `total_pred`, `fn` expostos. |
| 5 | Média | `np.argsort(-scores)` sem ordenação estável: empates podiam gerar métricas diferentes conforme a ordem de entrada. | `kind="stable"` + teste de invariância à ordem. |
| 6 | Baixa | Sem tipos, docstrings ou testes. | Docstrings, *type hints* e 23 testes. |

O coração do casamento guloso (cada GT usado uma vez, duplicata = falso
positivo) já estava correto e foi preservado.

### 3.3 Q1 — `detector_webcam.py`

| # | Severidade | Problema | Correção |
| --- | --- | --- | --- |
| 1 | Crítica | Tudo no nível do módulo: `hub.load(...)`, `VideoCapture(0)` e o `while` rodavam **no import**. Importar o arquivo abria a câmera e bloqueava para sempre; impossível testar ou reutilizar. | `main()`, `if __name__ == "__main__"`, TensorFlow importado dentro do construtor. |
| 2 | Alta | Se a câmera não abrisse, o `while cap.isOpened()` simplesmente não executava: encerrava **sem mensagem e com código 0**. | `abrir_camera()` valida `isOpened()` e levanta `RuntimeError` com instruções; `main()` retorna código de erro. |
| 3 | Alta | Sem `try/finally`: exceção ou `Ctrl+C` deixavam a câmera travada e as janelas abertas. | `finally` libera captura, fecha janelas e encerra a thread de inferência. |
| 4 | Média | FPS incorreto: `1/(time.time()-inicio)` media só a inferência, era instantâneo e podia dividir por ~0; o rótulo "FPS" sugeria a taxa real do loop. | Média móvel de 30 frames com `time.perf_counter`, incluindo captura, inferência e desenho. |
| 5 | Média | Caixas não eram limitadas ao frame: `int(xmax*w)` podia chegar a `w` (fora da imagem) e rótulos podiam ter coordenadas negativas. | `converter_caixa()` com *clipping* e garantia de pelo menos 1 pixel. |
| 6 | Média | Nenhuma validação da origem do modelo; qualquer URL/esquema era aceito (inclusive HTTP). | Exige HTTPS para modelos remotos; aceita diretório local (`--modelo`) para uso offline/auditado. |
| 7 | Média | Erros de download/modelo apareciam como traceback cru. | Mensagens amigáveis com dica de cache/conexão. |
| 8 | Média | Trackbar em 0% desenhava as ~100 detecções de baixa confiança. | Limiar mínimo de 1% e `break` na primeira detecção abaixo do limiar (modelo já ordenado). |
| 9 | Baixa | Câmera 0 fixa, sem modo headless, sem `ESC`, sem detectar fechamento da janela. | CLI (`--camera`, `--confianca`, `--imagem`, `--saida`), `ESC`, `getWindowProperty`. |
| 10 | Baixa | Rótulos sem fundo, difíceis de ler; mapa COCO com só 20 classes. | Fundo no texto + ~40 classes traduzidas, com fallback "Classe N". |

**Otimização testada e revertida:** envolver o modelo em `tf.function` foi
medido em **103 ms/frame** contra **78 ms** da chamada eager, e redimensionar
para 300×300 não trouxe ganho (o modelo já redimensiona internamente). As duas
ideias foram removidas para manter o código simples e mais rápido.

### 3.4 Dependências e repositório

| # | Severidade | Problema | Correção |
| --- | --- | --- | --- |
| 1 | Alta | `requirements.txt` usava apenas `>=`: builds não reprodutíveis, atualizações silenciosas e risco de quebra de API (ex.: `mtcnn>=0.1.1` instalou 1.0.0, cuja API difere). | Versões exatas + `requirements.lock.txt` com todas as dependências transitivas. |
| 2 | Média | `seaborn` não era importado em lugar algum, mas puxava `pandas` e aumentava a superfície de dependências. | Removido das dependências (documentado). |
| 3 | Média | Arquivos `=0.1.1` e `=0.3.2` (0 bytes) commitados: criados por `pip install mtcnn>=0.1.1` **sem aspas** — o shell interpretou `>` como redirecionamento. | Arquivos removidos; padrão `=*` no `.gitignore`; aviso no README. |
| 4 | Média | README com uma única linha, sem instruções de execução. | README completo. |
| 5 | Baixa | `.gitignore` não cobria caches, resultados, metadados nem artefatos de shell. | Atualizado. |
| 6 | Média | 5 screenshots com o rosto do usuário estavam versionados (foram adicionados antes da regra `*.png`). | Recomendação na seção 7 (não removi o histórico sem pedir). |

---

## 4. Segurança

### 4.1 Achados e mitigações

| Severidade | Achado | Evidência | Mitigação aplicada | Risco residual |
| --- | --- | --- | --- | --- |
| Alta | **Supply chain**: dependências sem pinos podiam ser trocadas/atualizadas a qualquer instalação. | `requirements.txt` original só com `>=` | Pinos exatos + lock; instalação a partir de versões auditadas. | Ainda é necessário confiar no PyPI; hashes não foram fixados (ver 7). |
| Alta | **Desserialização de embeddings**: o padrão comum (`np.load` com pickle) permitiria execução de código ao carregar um `.npz` malicioso. | Não existia código, mas o formato `.npz` é o natural para a Q2 | `np.load(..., allow_pickle=False)` em todas as cargas + teste que rejeita `.npz` com objetos Python. | Baixo: arquivos sem pickle. |
| Média | **Integridade da base**: nada impedia editar `embeddings.npz` (trocando centroides/embeddings). | — | Sidecar `*.meta.json` com SHA-256; verificação na carga; validação de normas e de coerência centroide↔amostras; escrita atômica. | Quem controla o diretório pode regravar base + hash; para isso seria preciso assinatura digital. |
| Média | **Modelo remoto**: `hub.load(URL)` baixa e executa um SavedModel de terceiros. | URL `https://tfhub.dev/...` | HTTPS obrigatório, URL fixa em versão específica (`/2`), opção de modelo local para auditoria, cache offline. | Inerente a modelos pré-treinados; a origem (TF Hub oficial) é tratada como confiável. |
| Média | **`setuptools` 80.10.2** tem 2 vulnerabilidades únicas (3 avisos, pois PYSEC-2026-3447 aparece duplicado): PYSEC-2026-3447 (bypass de exclusão de arquivos em sdist no macOS, corrigido em 83.0.0) e GHSA-xmj3-9gf7-h52w (escape de caminho em instalação legada de wheel no Windows, corrigido em 84.1.0). | `pip-audit` | Mantido `<81` porque o **TensorFlow Hub 0.16.1 usa `pkg_resources`**, removido no setuptools 84 (testado: `ModuleNotFoundError`). | **Aceito e documentado.** As falhas são de *build/instalação* (macOS/Windows) e exigem pacote não confiável; não há caminho de exploração no runtime Linux deste projeto. Reavaliar quando o TF Hub remover `pkg_resources`. |
| Média | **Privacidade/LGPD**: imagens de rostos são dados biométricos (dado pessoal sensível, art. 5º, II). Havia screenshots com o rosto do usuário no repositório. | 5 PNGs versionados | Processamento 100% local; nenhuma imagem sai da máquina; documentação de consentimento; `.gitignore` para imagens. | Fotos permanecem no histórico Git; remover se o repositório for público (seção 7). |
| Baixa | **Recursos não liberados** (câmera, janelas, thread) em caso de erro. | `cap.release()` só no fim do script | `try/finally` em todos os loops; thread encerrada com *sentinel* e `join`. | Baixo. |
| Baixa | **Artefatos de shell** (`=0.1.1`, `=0.3.2`) commitados por falta de aspas. | `git ls-tree` | Removidos; `.gitignore`; aviso no README. | Baixo. |
| Info | **`keras-facenet` verifica SHA-256** dos pesos baixados (ponto positivo), mas usa `assert` para a verificação — com `python -O` o assert é desativado. | `keras_facenet/utils.py` | Dependência fixada; não executar com `-O`. | Baixo; corrigível apenas no upstream. |
| Info | `TF Hub` usa `pkg_resources`, módulo descontinuado. | Warning em runtime | `setuptools<81` pinado e explicado. | Médio prazo: migrar quando houver versão nova. |

### 4.2 O que **não** foi encontrado

- Nenhum segredo, token ou senha no repositório.
- Nenhum `eval`, `exec`, `pickle.load`, `os.system`, `subprocess` ou SQL.
- Nenhum envio de imagens/frames para a rede (além do download único dos pesos).
- Bandit: **0 achados** em 2.905 linhas (nenhum `#nosec`).

### 4.3 Boas práticas já presentes

- O código original **não** usava `pickle` para nada.
- O mapa COCO de classes estava correto (verificado empiricamente: pessoa=1,
  cadeira=62, garrafa=44).
- O casamento de caixas em `avaliacao_metricas.py` seguia o protocolo correto.

---

## 5. Melhorias de engenharia (além de bugs)

- **CLI completa** nas duas questões, com `--help`, validação de faixas e
  códigos de saída (0 sucesso, 1 erro de modelo, 2 erro de dados).
- **Modo imagem** (`--imagem`/`--saida`) para testar sem webcam e gerar
  evidências para o relatório.
- **Testabilidade**: TensorFlow importado sob demanda; funções puras
  (`converter_caixa`, `normalizar`, `prever`, `iou_caixas`, `recortar_rosto`)
  testadas sem GPU/rede.
- **Persistência atômica** da base (arquivo temporário + `os.replace`), evitando
  base truncada em interrupção.
- **Validação de consistência** da base: normas L2 unitárias, contagens,
  rótulos e centroides recalculados.
- **Rejeição de ambiguidade**: além do limiar, exige margem sobre o 2º colocado
  (evita "quase empate" virar nome errado).
- **Rastreamento por IoU** + moda dos últimos rótulos: reduz tremulação.
- **Processamento assíncrono**: a webcam continua a ~30 FPS enquanto MTCNN +
  FaceNet (≈543 ms/frame no CPU) processam em segundo plano; frames antigos são
  descartados.
- **Cache do FaceNet configurável** e fallback quando o home é somente leitura
  (caso de sandbox/contêiner).
- **Métricas de avaliação** com matriz de confusão em PNG e JSON, backend Agg
  (funciona sem display).
- **Nomes e mensagens em português**, com acentuação correta nos textos.

---

## 6. Resultados da validação

### 6.1 Testes automatizados

```bash
python -m unittest discover -s tests -v
# Ran 87 tests ... OK
```

Cobrem IoU (incluindo caixas degeneradas/inválidas), AP conhecido, duplicatas,
limiar, ordem, casos vazios, conversão de coordenadas, FPS, normalização,
cosseno, ambiguidade, desconhecido, base vazia, round-trip de `.npz`, rejeição
de pickle, adulteração por hash, rastreamento, thread assíncrona e leitura de
imagens.

### 6.2 Q1 — execução real

Frame de 640×480 (screenshot do projeto), limiar 0,50:

```
Pessoa 70.7%  caixa=(86, 123, 636, 480)
```

Com limiar 0,30 aparecem também cadeira, garrafa e falsos positivos de baixa
confiança — comportamento esperado do SSD.

Desempenho medido: **≈78 ms/frame (≈13 FPS)** em CPU, 640×480, chamada eager.

### 6.3 Q2 — execução real de ponta a ponta

Base de teste com duas pessoas (imagens públicas), embeddings de 512 D:

| Comparação | Similaridade de cosseno |
| --- | --- |
| mesma pessoa (duas fotos) | **0,857** |
| pessoas diferentes | **0,004** |
| pessoas diferentes (2º par) | **0,106** |

Reconhecimento:

- foto de teste da pessoa A → **A** (0,840);
- pessoa B → **B** (0,995);
- pessoa B contra base que só tem A → **Desconhecido** (−0,008);
- avaliação no conjunto de teste → acurácia 100% (2 imagens; conjunto mínimo,
  usado só como *smoke test*).

Desempenho síncrono: **≈543 ms/frame (1,84 FPS)** — por isso o modo assíncrono é
o padrão na webcam.

### 6.4 Segurança

```
bandit -r q1_object_detection q2_face_recognition tests
# No issues identified. (High/Medium/Low = 0)

pip-audit -r requirements.lock.txt
# 3 avisos (2 IDs únicos) em 1 pacote: setuptools 80.10.2
#   PYSEC-2026-3447  -> corrigido em 83.0.0
#   GHSA-xmj3-9gf7-h52w -> corrigido em 84.1.0
# (incompatível com TF Hub 0.16.1 — ver 4.1)

pip check
# No broken requirements found.

ruff check q1_object_detection q2_face_recognition tests
# All checks passed!
```

---

## 7. Riscos residuais e recomendações

1. **Remover os screenshots com rosto do histórico Git** se o repositório for
   público:
   ```bash
   git rm --cached "Q1 - Deteccao de Objetos (SSD MobileNet V2)_screenshot_06.12.2026"*.png
   git commit -m "Remove screenshots com dados pessoais"
   # para apagar do histórico: git filter-repo --path-glob '*screenshot*.png' --invert-paths
   ```
   Mantenha o consentimento documentado para as fotos do dataset (LGPD).
2. **Hashes nas dependências**: gerar `requirements.lock.txt` com
   `pip-compile --generate-hashes` e instalar com `--require-hashes`; isso fecha
   o risco de troca de pacote no índice.
3. **CI**: rodar `unittest`, `bandit` e `pip-audit` em cada push. Quando o
   TensorFlow Hub atualizar, subir `setuptools` para ≥ 84.1.0 e remover o pin.
4. **Anti-spoofing (liveness)**: reconhecimento facial sem prova de vida pode
   ser enganado por foto/vídeo. Para uso além de demonstração, adicionar
   detecção de vivacidade (ex.: movimento, profundidade, modelo dedicado).
5. **Ajuste de limiar com base científica**: separar treino/validação/teste e
   escolher o limiar por EER ou curva ROC na validação — nunca no teste.
6. **Dataset maior**: 3–10 fotos por pessoa, variações de pose, iluminação e
   expressão; o conjunto de avaliação deve ter dezenas de imagens por pessoa.
7. **Desempenho**: para mais FPS, considerar GPU (`tf.config`), modelos menores
   (MobileFaceNet) ou exportar para ONNX/OpenCV DNN.
8. **`assert` do keras-facenet**: não executar com `python -O`.

---

## 8. Conclusão

O projeto agora **funciona de ponta a ponta**, tem métricas corretas e
testáveis, tratamento de erros e de recursos, e uma postura de segurança
explícita (HTTPS, sem pickle, hash de integridade, auditoria de dependências e
documentação de risco residual). O único risco de segurança conhecido que não
pôde ser eliminado — `setuptools<81` — é uma exigência do TensorFlow Hub 0.16.1
e foi documentado com condições de exploração e plano de migração.

---

### Referências

- COCO label map / TensorFlow Object Detection API.
- TF Hub — SSD MobileNet V2 v2: <https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2>
- Average Precision (VOC2010+/COCO) — *The PASCAL Visual Object Classes
  Challenge*.
- Zhang et al., *Joint Face Detection and Alignment Using Multi-task Cascaded
  Convolutional Networks* (MTCNN), 2016.
- Schroff et al., *FaceNet: A Unified Embedding for Face Recognition and
  Clustering*, 2015.
- OSV / pip-audit: <https://osv.dev>, <https://pypi.org/project/pip-audit/>
- LGPD — Lei nº 13.709/2018, art. 5º, II (dado biométrico), arts. 7º e 11.
