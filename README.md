# Supramodal Research

Studio esplorativo delle rappresentazioni supramodali nei modelli di intelligenza artificiale multimodali, con particolare attenzione alla rappresentazione della numerosità e alla sua generalizzazione tra audio e video.

## Obiettivo

Il progetto nasce dalla seguente domanda: un modello multimodale è in grado di rappresentare la stessa informazione numerica indipendentemente dalla modalità sensoriale attraverso cui viene acquisita?

L'esperimento studia il conteggio di azioni ripetute nel tempo. Lo stesso evento viene presentato al modello separatamente come audio e come video, mantenendo costanti la numerosità di riferimento e la richiesta testuale. L'analisi si sviluppa su quattro livelli:

1. **Comportamento manifesto:** capacità del modello di generare la numerosità corretta nelle due modalità e concordanza cross-modale sugli stessi eventi.
2. **Decodificabilità interna (Linear Probing):** recupero lineare della numerosità dalle attivazioni dei singoli stati rappresentazionali, sia intra-modalmente sia in trasferimento cross-modale.
3. **Geometria rappresentazionale (RSA):** organizzazione delle dissimilarità tra stimoli lungo la profondità del modello, controllando l'effetto della lunghezza delle sequenze.
4. **Allineamento direzionale:** confronto geometrico diretto tra i vettori dei pesi appresi dai decoder audio e video nello stesso spazio delle attivazioni.

L'obiettivo successivo è verificare il ruolo causale delle eventuali componenti condivise tramite *activation steering* e *activation patching*, replicare l'analisi su modelli di scala e architettura differenti ed estendere lo studio alle operazioni di ragionamento numerico.

## Dataset

Il dataset utilizzato è [XModBench](https://huggingface.co/datasets/RyanWW/XModBench), da cui viene selezionato il sottotask `04_temporal/count`, basato su ExtremCountAV.

Le 500 annotazioni audio e le 500 annotazioni video vengono allineate tramite l'identificativo dello stimolo, rimuovendo i duplicati coerenti ed escludendo le annotazioni ambigue, le etichette discordanti e le coppie con file mancanti. Il manifest risultante (`data/dataset/count_pairs.csv`) contiene **143 coppie audio-video**, con numerosità comprese tra **2 e 10** e campi `event_id`, `audio_path`, `video_path`, `numerosity` e `operation`.

Durante l'inferenza pilota quattro file video sono risultati non decodificabili con PyAV (`InvalidDataError: moov atom not found`) e sono stati registrati separatamente senza conteggiarli come errori del modello. Le analisi rappresentazionali utilizzano quindi **139 coppie complete**, riconducibili a **134 potenziali video sorgente** (assumendo che suffissi come `.00` e `.01` indichino segmenti dello stesso filmato originale).

## Modelli e protocollo sperimentale

### Configurazione di riferimento (studio pilota)

Lo studio pilota è stato eseguito con [WeMM-Video-2B](https://huggingface.co/tencent/WeMM-Video-2B) in precisione BF16, senza quantizzazione, su una NVIDIA GB10 Grace Blackwell.

| Parametro | Configurazione |
| --- | --- |
| Python | 3.12 |
| PyTorch | 2.10.0+cu130 |
| Transformers | 5.2.0 |
| Modalità | Audio-only e video-only (traccia audio esclusa dal video) |
| Generazione | Greedy decoding (`do_sample=False`), `max_new_tokens=16`, thinking disabilitato |
| Frame rate richiesto | 8 FPS |
| Numero massimo di frame | 256 |
| Budget video in pixel | 8.388.608 |
| Decoder | SoundFile (audio), PyAV (video) |

Il prompt è identico per entrambe le modalità:

```text
How many times does the action repeat? Respond with a single integer.
```

A differenza del benchmark originale a scelta multipla, il compito viene formulato a risposta numerica aperta per evitare che le alternative suggeriscano al modello la scala delle possibili quantità.

### Matrice dei modelli

La pipeline è parametrizzata (`src/config.py`, `src/modeling.py`) tramite i flag `--model` e `--run-name` per confrontare modelli densi di diversa scala, architetture *Mixture of Experts* e modelli *encoder-free*:

| Chiave CLI (`--model`) | Cartella in `models/` | Architettura | Obiettivo sperimentale |
| --- | --- | --- | --- |
| `wemm-2b` | `WeMM-Video-2B` | Dense, encoder dedicati | Studio pilota |
| `wemm-4b` | `WeMM-Video-4B` | Dense, encoder dedicati | Scaling |
| `wemm-9b` | `WeMM-Video-9B` | Dense, encoder dedicati | Scaling |
| `wemm-35b-a3b` | `WeMM-Video-35B-A3B` | Mixture of Experts | Routing e specializzazione funzionale |
| `gemma4-12b` | `Gemma-4-12B-Unified` | Dense, encoder-free | Confronto architetturale |

## Struttura del progetto

```text
supramodal_research/
├── data/
│   ├── raw/
│   │   ├── annotations/             # audio_text.jsonl, video_text.jsonl
│   │   └── media/                   # ExtremCountAV/*.wav, *.mp4
│   └── dataset/
│       └── count_pairs.csv          # Manifest appaiato (generato una sola volta)
├── docs/                            # Note di laboratorio e report del pilota
├── models/                          # Cartelle locali dei pesi dei modelli
├── output/
│   └── <run_name>/                  # Es. pilota/, wemm-4b/, wemm-9b/, wemm-35b-a3b/, gemma4-12b/
│       ├── config.json              # Configurazione e hash SHA-256 del dataset
│       ├── predictions.jsonl        # Log incrementale per ripresa inferenza
│       ├── predictions.csv          # Tabella completa delle predizioni comportamentali
│       ├── metrics.json             # Metriche comportamentali aggregate e accordo
│       ├── by_numerosity.csv        # Prestazioni disaggregate per numerosità reale
│       ├── corrupted_files.csv      # Stimoli esclusi per errori di decodifica
│       ├── hidden_states/           # audio.npy, video.npy, metadata.csv, config.json
│       ├── linear_probe/            # metrics.csv, predictions.csv, splits.csv, config.json
│       ├── rsa/                     # metrics.csv, permutation.csv, *_rdm.npy, *.png
│       └── probe_alignment/         # metrics.csv, weights.npz, alignment.png, config.json
├── src/
│   ├── config.py                    # Registro modelli, percorsi e costanti condivise
│   ├── modeling.py                  # Caricamento modelli, decoder PyAV/SoundFile, prefill
│   ├── 01_build_dataset.py          # Costruzione dataset appaiato (eseguito 1 volta)
│   ├── 02_run_behavioral.py         # Inferenza comportamentale e gestione file corrotti
│   ├── 03_extract_hidden_states.py  # Estrazione hidden states dell'ultimo token di prefill
│   ├── 04_linear_probe.py           # Linear probing intra- e cross-modale
│   ├── 05_rsa.py                    # Representational Similarity Analysis + FWER
│   └── 06_probe_alignment.py        # Allineamento direzionale pesi + vettori steering
├── .gitignore
├── README.md
└── requirements.txt
```

## Installazione e preparazione dei dati

Dalla directory principale del progetto:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Sulla macchina ARM64 con NVIDIA GB10 utilizzata nel pilota è stata installata la build CUDA 13.0 di PyTorch:

```bash
python -m pip install torch==2.10.0+cu130 torchvision==0.25.0+cu130 \
    --index-url [https://download.pytorch.org/whl/cu130](https://download.pytorch.org/whl/cu130)
python -m pip install transformers==5.2.0
python -m pip install -r requirements.txt
python -m pip check
```

La build di PyTorch deve essere adattata all'hardware e al driver disponibili. Verificare che CUDA sia utilizzabile prima di avviare i modelli:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

I decoder sostitutivi utilizzano SoundFile e PyAV per evitare la necessità di installare FFmpeg a livello di sistema; verificare che PyAV sia funzionante sulla piattaforma in uso.

### Download di dataset e modelli

1. Scaricare da XModBench le annotazioni `audio_text.jsonl` e `video_text.jsonl` in `data/raw/annotations/` ed estrarre i file multimediali di ExtremCountAV in `data/raw/media/ExtremCountAV/`.
2. Scaricare i pesi dei modelli nelle rispettive sottocartelle di `models/` (per i modelli della famiglia WeMM viene utilizzato `trust_remote_code=True`: verificare il sorgente del repository prima dell'esecuzione):

```bash
hf download tencent/WeMM-Video-2B --local-dir models/WeMM-Video-2B
```

## Esecuzione degli esperimenti

Eseguire gli script nell'ordine indicato dalla root del progetto con l'ambiente virtuale attivo.

```bash
# 1. Costruzione del manifest appaiato (da eseguire una sola volta)
python src/01_build_dataset.py

# 2. Esecuzione completa su un modello (es. pilota su wemm-2b)
python src/02_run_behavioral.py --model wemm-2b --run-name pilota
python src/03_extract_hidden_states.py --model wemm-2b --run-name pilota
python src/04_linear_probe.py --model wemm-2b --run-name pilota
python src/05_rsa.py --model wemm-2b --run-name pilota
python src/06_probe_alignment.py --model wemm-2b --run-name pilota
```

Per replicare l'intero protocollo su un altro modello della matrice (es. `wemm-4b`, `wemm-9b`, `wemm-35b-a3b` o `gemma4-12b`), il nome della sottocartella di output corrisponde per default alla chiave `--model`:

```bash
for step in 02_run_behavioral.py 03_extract_hidden_states.py 04_linear_probe.py 05_rsa.py 06_probe_alignment.py; do
    python "src/$step" --model wemm-4b
done
```

### 1. Analisi comportamentale (`02_run_behavioral.py`)

Il modello elabora tutte le coppie presenti in `data/dataset/count_pairs.csv`, prima nella modalità audio e poi nella modalità video. Le predizioni sono salvate progressivamente in `output/<run_name>/predictions.jsonl`, permettendo di riprendere esecuzioni interrotte senza ricalcolare gli stimoli già completati. Gli errori di decodifica vengono registrati in `corrupted_files.csv` ed esclusi dal denominatore dell'accuracy, mentre le risposte non numeriche su file validi vengono conteggiate come errori.

### 2. Estrazione delle hidden states (`03_extract_hidden_states.py`)

Viene estratto il vettore dell'ultima posizione del prompt durante il prefill, prima che la risposta generata venga incorporata nella sequenza. Sono inclusi anche gli stimoli con risposta comportamentale errata o non numerica, purché decodificati correttamente.

Le rappresentazioni sono salvate in `output/<run_name>/hidden_states/` come array NumPy `audio.npy` e `video.npy` di forma `(N_coppie, N_stati, hidden_dim)` in `float32` (nel pilota: `(139, 25, 2048)`, comprensivi dello stato di embedding iniziale), allineati tramite `metadata.csv`.

### 3. Linear probing (`04_linear_probe.py`)

Per ogni stato rappresentazionale viene addestrato un decoder Ridge con regolarizzazione fissata ($\alpha = \text{hidden\_dim}$), valutato tramite `GroupKFold` a 5 fold mantenendo nello stesso fold i segmenti riconducibili allo stesso potenziale video sorgente. Le stesse partizioni sono utilizzate nelle quattro condizioni (`Audio → Audio`, `Video → Video`, `Audio → Video`, `Video → Audio`).

Le metriche (MAE, $R^2$, Spearman $\rho$) sono calcolate sulle predizioni out-of-fold senza arrotondamento e confrontate con baseline costanti (media e mediana del training set) e con una baseline basata sul solo conteggio dei token (`log1p(tokens)`).

### 4. Representational Similarity Analysis (`05_rsa.py`)

Per ogni stato rappresentazionale vengono costruite matrici di dissimilarità (RDM) utilizzando la distanza coseno per le attivazioni e la differenza assoluta $D(i,j) = \vert{}n_i - n_j\vert{}$ per le numerosità reali, escludendo le coppie di segmenti provenienti dallo stesso video sorgente. Le associazioni (`audio-numerical`, `video-numerical`, `audio-video`) sono misurate tramite correlazione di Spearman sia grezza sia parziale (controllando differenza assoluta e media dei conteggi di token in entrambe le modalità).

La RSA numerica non controllata è accompagnata da un test bilaterale a 2.000 permutazioni con correzione FWER (*max-statistic* su stati e modalità) selezionando un evento per ciascuno dei 134 potenziali gruppi sorgente.

### 5. Allineamento direzionale dei decoder (`06_probe_alignment.py`)

Confronta direttamente nello spazio delle attivazioni $\mathbb{R}^{d}$ i vettori dei pesi appresi dai decoder Ridge audio e video sullo stesso fold (`cos_raw`), affiancando:

- il *noise ceiling* stimato dalla riproducibilità intra-modale tra fold diversi;
- la similarità coseno dopo ortogonalizzazione rispetto alla direzione che codifica il numero di token (`cos_raw_orth_tokens`);
- un test di permutazione FWER a 2.000 iterazioni sui gruppi sorgente;
- l'esportazione dei versori direzionali medi (`audio_dir`, `video_dir`, `shared_dir`) in `weights.npz` per i successivi interventi causali.

## Risultati preliminari (`WeMM-Video-2B`, `output/pilota/`)

### Comportamento

| Metrica | Audio | Video |
| --- | ---: | ---: |
| Stimoli valutati | 143 | 139 |
| Risposte esatte | 29 | 11 |
| Accuracy | 20,28% | 7,91% |
| Risposte numeriche valide | 100,00% | 98,56% |
| MAE | 2,098 | 3,277 |
| Spearman ($\rho$) | 0,474 | 0,216 |
| Errore medio con segno | −0,517 | −3,073 |
| Tempo medio per input (s) | 0,244 | 0,975 |

Su 139 coppie valutabili, 22 hanno prodotto lo stesso numero nelle due modalità (15,83%; 16,06% sulle 137 coppie con due risposte numeriche valide), ma soltanto 5 coppie hanno prodotto la risposta corretta in entrambe (3,60%, tutte con numerosità reale pari a 2). Nella modalità visiva l'83,94% delle predizioni valide (115/137) si concentra sulle risposte `1` e `2`, evidenziando un marcato collo di bottiglia nel readout linguistico.

### Linear probing e controllo dei token

| Condizione | Stato (miglior $\rho$) | Spearman ($\rho$) | $\rho$ parziale (controllo token) | MAE minimo (stato) | $R^2$ massimo |
| --- | ---: | ---: | ---: | ---: | ---: |
| Audio → Audio | 14 | 0,601 | 0,470 | 1,558 (13) | 0,349 |
| Video → Video | 15 | 0,574 | 0,425 | 1,542 (15) | 0,316 |
| Video → Audio | 16 | 0,502 | 0,327 | 1,890 (18) | 0,066 |
| Audio → Video | 15 | 0,253 | 0,093 | 1,889 (16) | 0,050 |

Per riferimento, la baseline mediana ottiene $\text{MAE} = 1,921$, mentre il decoder basato sul solo numero di token ottiene $\rho = 0,359$ ($\text{MAE} = 1,880$) nell'audio e $\rho = 0,412$ ($\text{MAE} = 1,849$) nel video. Le rappresentazioni interne codificano la numerosità in entrambe le modalità con precisione paragonabile, mentre il trasferimento cross-modale è asimmetrico (più efficace dal video all'audio e prevalentemente ordinale, con $R^2 = -0,191$ allo stato 16 per effetto dello shift di scala tra modalità).

### Representational Similarity Analysis (RSA)

| Confronto | Stato | RSA originale ($\rho$) | RSA parziale (controllo token) | Significatività FWER (non controllata) |
| --- | ---: | ---: | ---: | --- |
| Audio–Numerical | 16 | 0,188 | 0,181 | $p_{\text{FWER}} = 0,0005$ (stati 10–24 con $p < 0,05$) |
| Video–Numerical | 14 | 0,111 | 0,090 | $p_{\text{FWER}} = 0,0030$ (stati 14–24 con $p < 0,05$) |
| Audio–Video | 5 | 0,332 | 0,065 | — |
| Audio–Video | 16 | 0,178 | 0,090 | — |

Linear probing e RSA convergono sugli stati intermedi **14–16** come regione in cui l'informazione numerica è maggiormente accessibile. L'abbattimento di circa l'80% della somiglianza `Audio–Video` allo stato 5 dopo il controllo dei token mostra che la vicinanza geometrica nei primi layer riflette soprattutto la lunghezza degli input, mentre negli stati medio-alti emerge una componente numerica residua più stabile.

## Limiti e sviluppi futuri

* **Audit del dataset e dei confondenti percettivi:** ricostruire quantitativamente le esclusioni delle annotazioni originali, verificare la convenzione di raggruppamento dei video sorgente e affiancare al numero di token misure dirette di durata fisica, frequenza delle ripetizioni, contenuto semantico e sensibilità al campionamento a 8 FPS.
* **Inferenza completa sulle analisi residualizzate:** estendere i test di permutazione FWER con controllo dei gruppi sorgente al cross-modal decoding e alla RSA parziale, tenendo conto della selezione a posteriori dei layer.
* **Interventi causali:** utilizzare le direzioni estratte da `06_probe_alignment.py` (`weights.npz`) per esperimenti di *activation steering* e *activation patching* sul readout visivo, includendo direzioni ortogonali di controllo per verificare se la rappresentazione interna guidi causalmente la risposta generata.
* **Scaling, confronto architetturale e ragionamento numerico:** replicare l'intera pipeline sui modelli della matrice (`WeMM-Video-4B/9B/35B-A3B` e `Gemma 4 12B Unified`) ed estendere lo studio alle operazioni di ragionamento numerico.

## Riproducibilità

Per aggiornare l'elenco minimale delle dipendenze tramite `pip-chill`:

```bash
python -m pip install pip-chill
pip-chill --no-version | grep -vi '^pip-chill$' > requirements.txt
```


Conservare insieme ai risultati i file `config.json` generati automaticamente da ogni step. Il file `.gitignore` esclude dal controllo di versione `.venv/`, `.cache/`, `data/raw/`, `models/` e i tensori pesanti (`*.npy`, `*.npz`, `*.jsonl`), mantenendo tracciati il codice, il manifest `data/dataset/count_pairs.csv`, le configurazioni e le tabelle/figure riassuntive.