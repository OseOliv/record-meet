# record-meet

Gravador e transcritor de reuniões **100% local** para Linux, com captura de áudio via **PipeWire**, transcrição em tempo real com **`faster-whisper`** + **Silero VAD**, diarização de falantes via **`pyannote.audio`**, persistência em **PostgreSQL** e interface web local sem bots na chamada.

> **Aviso de Consentimento e Privacidade**
>
> **Sempre avise e obtenha o consentimento explícito de todos os participantes antes de iniciar a gravação ou transcrição de qualquer reunião.**
>
> O `record-meet` executa todo o processamento localmente na sua máquina (`127.0.0.1`), sem enviar áudio ou transcrições para APIs externas (a conexão de rede é usada apenas para baixar os modelos do Hugging Face na primeira execução). Ainda assim, o uso responsável e a conformidade com políticas internas e legislações aplicáveis (como a LGPD) são de responsabilidade de quem grava.

## Sumário

- [Visão Geral e Arquitetura](#visão-geral-e-arquitetura)
- [Requisitos de Hardware e Software](#requisitos-de-hardware-e-software)
- [Instalação](#instalação)
- [Pré-requisito: Hugging Face e `pyannote.audio`](#pré-requisito-hugging-face-e-pyannoteaudio)
- [Banco de Dados (PostgreSQL + Alembic)](#banco-de-dados-postgresql--alembic)
- [Verificação (Preflight) e Execução](#verificação-preflight-e-execução)
- [Guia de Uso](#guia-de-uso)
- [Limitações Conhecidas, Privacidade e Alternativas](#limitações-conhecidas-privacidade-e-alternativas)
- [Desenvolvimento e Testes](#desenvolvimento-e-testes)

---

## Visão Geral e Arquitetura

O sistema captura o monitor da saída de áudio padrão do sistema operacional no PipeWire (`Audio/Sink`) e, opcionalmente, o microfone padrão (`Audio/Source`) em paralelo como um segundo stream independente. As falas da saída do sistema passam por Silero VAD + `faster-whisper` + diarização `pyannote.audio`, enquanto as falas do microfone compartilham a mesma instância do `faster-whisper` e recebem diretamente o rótulo configurável (`MIC_SPEAKER_NAME`, padrão `Você`) sem passar pela diarização. Os segmentos dos dois streams são unificados cronologicamente por `t_ini` no PostgreSQL, na interface web local (HTML/CSS/JS vanilla, sem etapa de build e sem CDN externa) e na exportação `.txt`/`.md`.

```mermaid
flowchart LR
    PWS["PipeWire (Audio/Sink)<br/>Monitor da saída padrão<br/>48 kHz estéreo -> 16 kHz mono"]
    PWM["PipeWire (Audio/Source, opcional)<br/>Microfone padrão<br/>48 kHz estéreo -> 16 kHz mono"]
    WAV["Gravação .wav opcional<br/>(mixado quando mic ativo)<br/>DATA_DIR/recordings/"]
    VADS["Silero VAD + faster-whisper<br/>(instância compartilhada)"]
    VADM["Silero VAD + faster-whisper<br/>(rótulo direto: MIC_SPEAKER_NAME)"]
    DIAR["pyannote.audio<br/>Embeddings + matching por cosseno"]
    WEB["FastAPI + WebSocket (/ws)<br/>UI local em 127.0.0.1:8000"]
    DB["PostgreSQL 16<br/>SQLAlchemy + Alembic<br/>Unificação cronológica (t_ini)"]
    EXP["Exportação .txt / .md"]

    PWS -.-> WAV
    PWM -.-> WAV
    PWS --> VADS
    VADS --> DIAR
    DIAR --> WEB
    PWM --> VADM
    VADM --> WEB
    WEB --> DB
    DB --> EXP
```

### Desempenho Medido (RTF)

Resultados empíricos em português brasileiro (`language="pt"`, `vad_filter=True`, `beam_size=5`) documentados em [`docs/benchmarks/whisper-rtf.md`](docs/benchmarks/whisper-rtf.md):

| Dispositivo | Modelo | `compute_type` | RTF *warm* | Velocidade vs. tempo real | Uso típico |
| --- | --- | --- | ---: | ---: | --- |
| GPU (RTX 3060 12 GB) | `large-v3` | `float16` | **0.0735** | ~13.6x | Padrão em CUDA (máxima precisão) |
| CPU (i7-9700K) | `small` | `int8` | **0.1198** | ~8.3x | Padrão em CPU (`--device cpu`) |
| CPU (i7-9700K) | `medium` | `int8` | **0.3131** | ~3.2x | Alternativa de maior precisão em CPU |

### Endpoints Locais Principais

A aplicação FastAPI expõe a interface web em `/` e a API local:

- `GET /api/status`: estado do servidor, sessão ativa, dispositivo GPU/CPU, dispositivo de áudio e conexão com o banco.
- `POST /api/recordings/start` e `POST /api/recordings/stop`: inicia e encerra uma gravação.
- `GET /api/meetings` e `GET /api/meetings/{id}`: lista reuniões salvas e retorna detalhes/segmentos de uma reunião.
- `POST` / `PATCH /api/meetings/{id}/voices/{voice_id}`: nomeia ou renomeia uma voz detectada (com atualização retroativa das falas).
- `GET /api/meetings/{id}/export?format=txt|md`: exporta a transcrição em texto puro ou Markdown.
- `WS /ws`: canal WebSocket para atualizações em tempo real na aba **Ao vivo**.

---

## Requisitos de Hardware e Software

| Componente | Requisito | Observações |
| --- | --- | --- |
| **Sistema operacional** | Linux com **PipeWire** | Necessita `pw-record` (`pipewire-utils`/`pipewire`), `wpctl` (`wireplumber`) e/ou `pw-dump` no `PATH`. |
| **Python e pacotes** | **Python 3.12** (`>=3.12,<3.13`) e **`uv`** | Dependências gerenciadas via `pyproject.toml` e `uv.lock`. |
| **GPU (recomendado)** | NVIDIA com driver CUDA compatível | Referência: RTX 3060 12 GB VRAM (~3–4 GB VRAM para `large-v3` em `float16`). |
| **Bibliotecas CUDA** | Instaladas automaticamente no Linux via `uv sync` | `torch==2.5.1` e `torchaudio==2.5.1` (índice `pytorch-cu124`), `nvidia-cublas-cu12` e `nvidia-cudnn-cu12>=9.1,<10`. |
| **CPU (fallback)** | CPU moderna x86_64 (sem GPU) | Em máquinas sem GPU/CUDA, inicie explicitamente com `--device cpu` ou `DEVICE=cpu` (`small`/`int8` por padrão), pois o preflight bloqueia a subida em modo `cuda`. O fallback automático para CPU atua apenas em tempo de execução caso o carregamento do modelo na GPU falhe (ex.: GPU ocupada ou sem VRAM). |
| **Banco de dados** | **PostgreSQL 16** | Pode subir localmente via [`docker-compose.yml`](docker-compose.yml) (Docker) ou usar um PostgreSQL já instalado na máquina. |
| **Diarização** | Conta Hugging Face + `HF_TOKEN` | Obrigatório apenas para separação de falantes; sem ele, a transcrição segue em modo degradado. |

> **Nota sobre CUDA no Linux:** o módulo `src/runtime.py` (`bootstrap_cuda_libraries`) descobre e pré-carrega automaticamente as bibliotecas compartilhadas `libcublasLt.so.12`, `libcublas.so.12`, `libcudnn.so.9`, `libcudnn_ops.so.9` e `libcudnn_cnn.so.9` instaladas no ambiente virtual pelo `uv sync` (e também aceita bibliotecas NVIDIA do sistema, se presentes).

---

## Instalação

### 1. Instalar utilitários do PipeWire no Linux

Verifique se os binários do PipeWire já estão disponíveis:

```bash
which pw-record wpctl pw-dump
```

Se algum estiver ausente, instale os pacotes correspondentes à sua distribuição:

```bash
# Ubuntu / Debian
sudo apt update && sudo apt install -y pipewire-utils wireplumber

# Fedora
sudo dnf install -y pipewire-utils wireplumber

# Arch Linux
sudo pacman -S pipewire wireplumber
```

### 2. Clonar o repositório e instalar dependências Python

Certifique-se de ter o [`uv`](https://docs.astral.sh/uv/) e o Python 3.12 instalados, depois execute:

```bash
git clone https://github.com/OseOliv/record-meet.git
cd record-meet
uv sync
```

### 3. Configurar o arquivo `.env`

Crie seu `.env` a partir do modelo [`.env.example`](.env.example):

```bash
cp .env.example .env
```

O arquivo `.env` já está listado no `.gitignore` e **nunca deve ser versionado** nem compartilhado com segredos reais.

#### Variáveis de ambiente

| Variável | Padrão no `.env.example` | Descrição |
| --- | --- | --- |
| `HF_TOKEN` | *(vazio)* | Token de leitura (*Read*) do Hugging Face para diarização com `pyannote.audio`. |
| `DIARIZATION_MODEL` | `pyannote/speaker-diarization-3.1` | Pipeline de diarização do `pyannote.audio`. |
| `DIARIZATION_EMBEDDING_MODEL` | *(vazio)* | Modelo opcional de embeddings avulso; vazio reutiliza o embedder interno do pipeline. |
| `DIARIZATION_SIMILARITY_THRESHOLD` | `0.55` | Limiar de similaridade de cosseno (`0.0`–`1.0`, faixa típica `0.45`–`0.65`) para associar vozes. |
| `DIARIZATION_MIN_NEW_VOICE_DURATION_S` | `1.5` | Duração mínima de fala ativa (em segundos) para permitir a criação de uma nova voz. |
| `DIARIZATION_SHORT_SEGMENT_SIMILARITY_THRESHOLD` | `0.35` | Piso de similaridade (`0.0`–`1.0`) aplicado a segmentos curtos sem criar novas vozes. |
| `DIARIZATION_NEW_VOICE_CONFIRMATION_COUNT` | `2` | Quantidade de trechos consistentes necessários para confirmar uma nova voz na zona intermediária de similaridade. |
| `DIARIZATION_INSTANT_NEW_VOICE_SIMILARITY_THRESHOLD` | `0.25` | Limiar de similaridade (`0.0`–`1.0`) abaixo do qual um trecho longo claramente distinto cria nova voz imediatamente. |
| `DIARIZATION_INSTANT_NEW_VOICE_DURATION_S` | `3.0` | Duração mínima de fala ativa (em segundos) para o atalho de criação imediata de nova voz distinta. |
| `DATABASE_URL` | `postgresql://record_meet:CHANGE_ME_LOCAL_ONLY@127.0.0.1:5432/record_meet` | URL de conexão PostgreSQL. Aceita `postgresql://`, `postgres://` ou `postgresql+psycopg://`. |
| `POSTGRES_USER` | `record_meet` | Usuário usado pelo [`docker-compose.yml`](docker-compose.yml). |
| `POSTGRES_PASSWORD` | `CHANGE_ME_LOCAL_ONLY` | Senha obrigatória no `.env` para o container do [`docker-compose.yml`](docker-compose.yml). Troque por uma senha local própria. |
| `POSTGRES_DB` | `record_meet` | Nome do banco usado pelo [`docker-compose.yml`](docker-compose.yml). |
| `POSTGRES_PORT` | `5432` | Porta local exposta em `127.0.0.1` pelo [`docker-compose.yml`](docker-compose.yml). |
| `DEVICE` | `cuda` | Dispositivo de inferência: `cuda` ou `cpu`. |
| `WHISPER_MODEL` | *(vazio)* | Modelo Whisper. Vazio usa `large-v3` em `cuda` e `small` em `cpu`. |
| `WHISPER_COMPUTE_TYPE` | *(vazio)* | Tipo de precisão do `ctranslate2`. Vazio usa `float16` em `cuda` e `int8` em `cpu`. |
| `WHISPER_LANGUAGE` | `pt` | Código do idioma principal da transcrição. |
| `HOST` | `127.0.0.1` | Endereço de bind do servidor web local. |
| `PORT` | `8000` | Porta do servidor web local. |
| `DATA_DIR` | `./data` | Diretório local para arquivos gerados (como gravações `.wav` opcionais). |
| `SAVE_WAV` | `false` | Define se o áudio bruto `.wav` é salvo por padrão ao gravar. |
| `CAPTURE_MIC` | `false` | Define se o microfone padrão do PipeWire (`Audio/Source`) é capturado por padrão em paralelo com a saída do sistema. |
| `MIC_SPEAKER_NAME` | `Você` | Nome do falante atribuído diretamente às falas capturadas pelo microfone. |

---

## Pré-requisito: Hugging Face e `pyannote.audio`

O pipeline padrão de diarização (`pyannote/speaker-diarization-3.1`) utiliza modelos com acesso controlado (*gated*) no Hugging Face. Para habilitar a separação de falantes:

1. Crie ou acesse sua conta no [Hugging Face](https://huggingface.co/).
2. Aceite os termos de uso de **ambos** os repositórios abaixo (os dois são obrigatórios):
   - [`pyannote/speaker-diarization-3.1`](https://huggingface.co/pyannote/speaker-diarization-3.1)
   - [`pyannote/segmentation-3.0`](https://huggingface.co/pyannote/segmentation-3.0)
3. Gere um **Access Token** com permissão **Read** em *Settings → Access Tokens* no Hugging Face.
4. Preencha a variável `HF_TOKEN` no seu `.env`:

```dotenv
HF_TOKEN=<seu_token_de_leitura_huggingface>
```

> **Modo degradado sem `HF_TOKEN`:** se `HF_TOKEN` não estiver definido (ou se o aceite dos termos nos dois modelos não tiver sido concluído), o `record-meet` continua gravando e transcrevendo normalmente, mas **sem diarização de falantes** (todas as falas são marcadas como `Desconhecido`).

---

## Banco de Dados (PostgreSQL + Alembic)

### Opção A: PostgreSQL via Docker Compose (recomendado)

1. No `.env`, defina uma senha local em `POSTGRES_PASSWORD` e use a mesma senha em `DATABASE_URL`.
2. Suba o serviço `postgres:16-alpine` (exposto apenas em `127.0.0.1:${POSTGRES_PORT:-5432}`):

```bash
docker compose up -d
```

### Opção B: PostgreSQL já instalado localmente

Crie o usuário e o banco no seu PostgreSQL local e configure `DATABASE_URL` no `.env` com `postgresql://`, `postgres://` ou `postgresql+psycopg://`.

### Migrações Alembic

As migrações do banco são aplicadas **automaticamente** na inicialização do servidor web (`auto_migrate=True`). Se preferir aplicá-las manualmente antes de subir o servidor:

```bash
uv run alembic upgrade head
```

---

## Verificação (Preflight) e Execução

Antes de iniciar o servidor, valide o ambiente (`pw-record`, CUDA/CPU, `HF_TOKEN` e `DATABASE_URL`) com `--check`. Para `DATABASE_URL`, o `--check` verifica apenas a presença e o formato/esquema da URL sem abrir conexão ativa; a conexão efetiva ao PostgreSQL e as migrações ocorrem ao iniciar o servidor:

```bash
# Validar ambiente com GPU (CUDA)
uv run record-meet --check

# Validar ambiente em modo CPU (sem exigir CUDA)
uv run record-meet --device cpu --check
```

### Subir o servidor local

```bash
# Modo padrão (GPU CUDA: large-v3 / float16)
uv run record-meet

# Modo CPU (fallback padrão: small / int8)
uv run record-meet --device cpu

# Modo CPU com maior precisão (medium / int8)
uv run record-meet --device cpu --model medium --compute-type int8
```

O comando também pode ser executado via `uv run python src` com as mesmas flags.

Com o servidor iniciado, abra no navegador:

- `http://127.0.0.1:8000` (ou `http://localhost:8000`)

### Flags da CLI (`record-meet`)

| Flag | Valores / Tipo | Descrição |
| --- | --- | --- |
| `--device` | `cuda` \| `cpu` | Sobrescreve `DEVICE` do `.env`. |
| `--host` | `HOST` | Sobrescreve `HOST` do `.env` (padrão `127.0.0.1`). |
| `--port` | `PORT` | Sobrescreve `PORT` do `.env` (padrão `8000`). |
| `--model` | `MODEL` | Sobrescreve `WHISPER_MODEL` do `.env`. |
| `--compute-type` | `COMPUTE_TYPE` | Sobrescreve `WHISPER_COMPUTE_TYPE` do `.env`. |
| `--check` | *(bandeira)* | Executa os preflight checks e encerra sem iniciar o servidor. |

---

## Guia de Uso

A interface web local é organizada em três abas: **Ao vivo**, **Reuniões** e **Exportar**.

### 1. Gravar e acompanhar em tempo real (aba **Ao vivo**)

1. Opcionalmente informe um **título** para a reunião.
2. Marque **Salvar áudio (.wav)** caso queira gravar o áudio capturado em disco (salvo em `DATA_DIR/recordings/recording-YYYYMMDD-HHMMSS-<id>.wav`; quando o microfone também estiver ativo, os dois streams são mixados no mesmo arquivo `.wav`).
3. Marque **Incluir microfone** se desejar capturar também o microfone padrão do PipeWire (`Audio/Source`) em paralelo com o áudio da chamada. As falas do seu microfone são transcritas e identificadas diretamente com o nome definido em `MIC_SPEAKER_NAME` (padrão `Você`), sem exigir identificação manual no painel **Vozes detectadas**.
4. Clique em **Gravar**. O topo da interface exibe o status da gravação, cronômetro, modo ativo (`GPU`/`CPU`), dispositivo de áudio monitorado, microfone ativo (quando habilitado) e estado da conexão WebSocket.
5. O `record-meet` captura o monitor do `Audio/Sink` padrão (e opcionalmente o `Audio/Source` padrão) em 48 kHz estéreo (`s16le`), converte para 16 kHz mono (`float32`) e acompanha automaticamente trocas de dispositivo padrão no PipeWire. Caso nenhum microfone esteja disponível, a gravação segue normalmente apenas com o áudio do sistema e exibe um aviso recuperável na interface.
6. As falas aparecem em tempo real no formato `[mm:ss] Nome: fala`, unificadas em ordem cronológica. Ao finalizar, clique em **Parar**.

### 2. Nomear vozes detectadas ("Quem é este?")

- Conforme novos falantes são identificados, eles aparecem no painel **Vozes detectadas** com destaque **"Quem é este?"**.
- Informe o nome do participante e confirme: todas as falas já registradas para aquela voz na reunião são atualizadas **retroativamente** na hora (e persistidas no PostgreSQL).
- **Mesclagem automática de vozes duplicadas:** caso a mesma pessoa tenha sido dividida em duas vozes (ex.: `Voz 1` e `Voz 2`), basta renomear ambas com o mesmo nome na mesma reunião — os perfis, contadores, centroide e falas são unificados automaticamente em memória, no PostgreSQL e na interface web.
- **Dica prática (15–30 s iniciais):** permitir que cada participante fale cerca de **15 a 30 segundos** de forma limpa e sem interrupções no começo da reunião ajuda o pipeline de embeddings a estabilizar a assinatura vocal e reduz trocas de falante no restante da chamada.

### 3. Calibrar o threshold de similaridade (`DIARIZATION_SIMILARITY_THRESHOLD`)

O matching incremental de vozes usa **similaridade de cosseno** (intervalo válido `0.0`–`1.0`, padrão **`0.55`**, faixa recomendada **`0.45`–`0.65`**):

- **Suba o valor** (ex.: `0.60`–`0.65`) se duas pessoas com vozes parecidas estiverem sendo agrupadas como o mesmo falante.
- **Baixe o valor** (ex.: `0.45`–`0.50`) se a mesma pessoa estiver sendo dividida em vários perfis de voz diferentes ao longo da reunião.
- **Calibração via logs `DEBUG`:** ao executar com nível de log `DEBUG` nos módulos `diarization`, cada segmento registra a similaridade calculada, a duração ativa, o `voice_id` atribuído e se houve criação de nova voz ou atualização do centroide, facilitando o ajuste fino do limiar para o seu ambiente.

> **Nota:** as variáveis do `.env` (incluindo `DIARIZATION_SIMILARITY_THRESHOLD`) são carregadas na inicialização; após alterar o valor, reinicie o servidor (`uv run record-meet`) para aplicar o novo limiar.

### 4. Consultar histórico e renomear vozes depois (aba **Reuniões**)

- Lista todas as reuniões persistidas no PostgreSQL.
- Permite abrir a transcrição completa de qualquer reunião anterior, renomear vozes que ficaram sem nome (ou corrigir nomes) e exportar diretamente.

### 5. Exportar transcrições (aba **Exportar**)

- Selecione uma reunião salva, visualize a prévia se desejar e baixe a transcrição em **`.txt`** ou **`.md`**.
- A exportação também pode ser baixada diretamente pela API local em `GET /api/meetings/{id}/export?format=txt` ou `format=md`.

---

## Limitações Conhecidas, Privacidade e Alternativas

- **Consentimento obrigatório dos participantes:** nunca grave reuniões sem avisar e obter permissão das pessoas envolvidas.
- **Captura de microfone (opt-in) e eco acústico:** a captura do microfone vem desativada por padrão (`CAPTURE_MIC=false`) por privacidade e para evitar eco. Ao habilitar **Incluir microfone** usando caixas de som sem cancelamento de eco, a voz dos outros participantes pode vazar pelo microfone e ser transcrita duplicada; recomenda-se usar **fone de ouvido / headset** ou o cancelamento de eco (AEC) do sistema/navegador.
- **Falas sobrepostas em canal único:** como todo o áudio da chamada chega mixado em um único canal de saída, falas simultâneas degradam a qualidade da transcrição e da diarização.
- **Vozes muito parecidas:** em chamadas longas ou com áudio comprimido, vozes com timbre semelhante podem ocasionalmente ser confundidas; ajustar `DIARIZATION_SIMILARITY_THRESHOLD` ajuda a equilibrar esse comportamento.
- **Alternativa quando você precisa de nomes reais automáticos da plataforma:** se o seu fluxo exige identificar automaticamente o nome de cada participante direto do Google Meet, Zoom ou Teams (ou capturar faixas separadas), considere usar um **bot de reunião self-hosted** como o **Vexa**. O *trade-off* explícito dessa abordagem é que um robô entra visivelmente como participante na chamada, ao contrário do `record-meet`, que opera de forma totalmente local na sua máquina.
- **Armazenamento local:** por padrão o servidor escuta apenas em `127.0.0.1`, a gravação de `.wav` fica desativada (`SAVE_WAV=false`) e todos os dados permanecem no seu PostgreSQL local e no diretório `DATA_DIR`.

---

## Desenvolvimento e Testes

Para validar lint, testes Python e testes do frontend no ambiente de desenvolvimento:

```bash
# Lint com Ruff
uv run ruff check .

# Suíte de testes Python
uv run pytest -v

# Testes de estado do frontend (Node.js)
node --test tests/frontend/state.test.mjs
```

Os detalhes completos e os comandos de reprodução dos benchmarks de transcrição estão em [`docs/benchmarks/whisper-rtf.md`](docs/benchmarks/whisper-rtf.md).
