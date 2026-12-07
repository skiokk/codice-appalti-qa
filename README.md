# codice-appalti-qa

Domande e risposte sul Codice dei contratti pubblici, D.Lgs. 31 marzo 2023, n. 36. Ogni risposta
cita l'articolo e il comma su cui si basa, si riferisce al testo **vigente alla data scelta
dall'utente**, e la qualità del sistema è misurata su un dataset di domande in italiano.

## Perché

I RUP, i buyer delle aziende sanitarie e dei comuni e le imprese che partecipano alle loro gare
hanno bisogno di risposte precise su un Codice che cambia di continuo. Dal 2023 è stato modificato
una ventina di volte, dal D.L. 51/2023 al correttivo del 2024 (D.Lgs. 209/2024) fino al
D.Lgs. 149/2026. Una procedura avviata nel 2024 è regolata dal testo del 2024, non da quello di
oggi. Un chatbot generico parafrasa a memoria, non cita nulla di verificabile e non sa quale
versione si applicava in quel momento.

Questo progetto risponde solo dal testo vigente ufficiale, alla data richiesta, mostrando accanto
alla risposta il passo citato e un link a Normattiva. È fatto per astenersi quando le fonti non
rispondono alla domanda, e pubblica quanto spesso risponde giusto.

Non c'è una demo online: per provarlo va avviato in locale come descritto in
[Avvio rapido](#avvio-rapido).

<p align="center">
  <img src="docs/images/answer.png" width="640" alt="Una risposta a &quot;Fino a che importo posso affidare direttamente un servizio?&quot; al 17 ottobre 2026: l'art. 50, comma 1, lett. b) consente l'affidamento diretto dei servizi sotto i 140.000 euro, con citazioni numerate collegate ai commi citati, ciascuno con la sua vigenza e l'atto che lo ha modificato">
</p>

<p align="center">
  <img src="docs/images/versions.png" width="640" alt="Pagina dell'art. 108, comma 4: il testo vigente alla data scelta e una tabella delle sue quattro versioni, dal testo originario del 1° aprile 2023 alla versione introdotta dalla L. 30 ottobre 2025, n. 164">
</p>

*Schermate (17 ottobre 2026). Sopra: una risposta con i commi citati, ciascuno con la sua
vigenza e l'atto modificativo. Sotto: un comma e le sue versioni nel tempo.*

## Funzionalità

- **Testo vigente a una data.** 20 testi vigenti di Normattiva, uno per ogni giorno in cui il
  testo è cambiato dal 2023-04-01 al 2026-08-26 (verificato fino al 2026-10-11), sono suddivisi
  in 2.814 unità (i commi e gli allegati) con 3.213 versioni. Ogni versione registra il suo
  intervallo di vigenza, datato al primo giorno in cui Normattiva la pubblica, e, quando
  Normattiva segna la modifica come tale, l'atto che l'ha introdotta. Anche le rubriche degli
  articoli sono datate.
- **Ricerca ibrida in PostgreSQL.** Ricerca testuale in italiano (`tsvector`) ed embedding
  multilingue locali (`intfloat/multilingual-e5-base` su CPU, pgvector HNSW), fusi con la
  reciprocal rank fusion e filtrati per data. I riferimenti espliciti come "art. 50, comma 1,
  lett. b)" vengono riconosciuti e messi per primi, e le sigle che il Codice scrive per esteso
  ("DEC", "DGUE", "OEPV") vengono cercate con le sue parole. I commi lunghi e le tabelle sono
  indicizzati anche come sotto-passaggi (uno per lettera, o finestre sovrapposte); la ricerca per
  passaggi è misurata e disponibile, ma non è predefinita, perché non ha battuto la base sulle
  domande tenute da parte.
- **Riordino.** Per le risposte, 40 candidati dalla ricerca lessicale, per unità e per passaggi
  vengono riordinati da Claude Haiku 5.5, che li legge e mette per primi quelli utili (output
  strutturato, circa 0,002 $ a domanda). Sulle 36 domande tenute da parte porta l'MRR da 0,797 a
  0,976-0,982 e mette un comma atteso tra i primi 5 per 35 e 36 di esse in due esecuzioni.
- **Risposte con citazioni.** Claude tramite la Messages API di Anthropic con le citazioni
  native: ogni comma è un documento e l'API restituisce il passo esatto citato. Si possono
  confrontare modelli open-weight su Groq, e un provider finto deterministico fa girare tutto
  offline senza chiave API.
- **Astensione.** Quando la ricerca non restituisce nulla, quando il modello dichiara che le
  fonti non rispondono (`NON_TROVATO`) o quando nessuna citazione rimanda a una fonte, la
  risposta è "le fonti non consentono di rispondere" invece di un tentativo. Con il corpus
  indicizzato la ricerca ibrida e quella semantica restituiscono sempre k fonti, quindi in
  pratica la decisione spetta al modello. Una soglia di pertinenza (`MIN_RELEVANCE_SCORE`) può
  far astenere il sistema prima di chiamarlo, ma non è ancora calibrata (predefinita 0, spenta);
  sarà calibrata sulle domande senza risposta quando saranno verificate.
- **Misurato.** Un dataset di 81 domande in italiano (con risposta, temporali, senza risposta,
  con più riferimenti) con i riferimenti canonici attesi. Misura recall e MRR della ricerca,
  precision e recall delle citazioni, accuratezza dell'astensione e correttezza delle risposte
  (giudice LLM), con andata e ritorno in xlsx per la revisione umana.
- **Pensato per la PA.** Bootstrap Italia, WCAG 2.1 AA, funziona senza JavaScript, una Content
  Security Policy rigorosa, limiti di frequenza e un registro d'uso che non salva mai gli
  indirizzi IP in chiaro.

## Architettura

```mermaid
flowchart LR
    N[("Normattiva<br/>XML Akoma Ntoso<br/>un testo per ogni modifica")] --> I["ingest<br/>analisi · versioni · caricamento"]
    I --> DB[("PostgreSQL 16<br/>units · unit_versions · events<br/>tsvector (italian) + pgvector")]
    E["embed<br/>multilingual-e5-base (CPU)"] --> DB
    U(["Utente:<br/>domanda + data"]) --> W["web<br/>FastAPI · htmx · Bootstrap Italia"]
    W --> A["answer<br/>validazione · ricerca · generazione · astensione"]
    A --> R["retrieval<br/>lessicale + semantica → RRF<br/>vigente alla data"]
    A --> K["rerank<br/>Claude Haiku 5.5<br/>40 candidati"]
    K --> R
    R --> DB
    A --> L{"Provider LLM"}
    L --> C["Claude<br/>citazioni native"]
    L --> G["Groq<br/>marcatori numerati"]
    L --> F["Fake<br/>offline, deterministico"]
    V["evaluation<br/>dataset · metriche · giudice · report"] --> A
    V --> R
    V -. "eval/results/latest.json<br/>latest_retrieval.json" .-> W
```

| Pacchetto | Ruolo |
| --- | --- |
| `appalti_qa.ingest` | scarica, analizza e versiona i testi di Normattiva; carica PostgreSQL |
| `appalti_qa.retrieval` | embedding, ricerca lessicale / semantica / ibrida, consultazione, storico delle versioni |
| `appalti_qa.llm` | provider Anthropic, Groq e finto dietro un unico protocollo; il riordinatore |
| `appalti_qa.answer` | il flusso di risposta: validazione, ricerca e riordino, generazione, astensione |
| `appalti_qa.web` | interfaccia web in italiano e API JSON |
| `appalti_qa.evaluation` | controlli sul dataset, metriche, giudici, report, revisione in xlsx |

Il contratto tra i moduli è in [docs/architecture.md](docs/architecture.md), le scelte di
progetto in [docs/decisions.md](docs/decisions.md), e ogni modulo ha una pagina in
[docs/modules](docs/modules) (documentazione in inglese).

## Come funzionano le versioni nel tempo

Normattiva pubblica il testo vigente del Codice in XML Akoma Ntoso per qualsiasi *dataVigenza*.
Il downloader legge le date delle modifiche dal ciclo di vita dell'atto e scarica il testo vigente
in ciascuna di esse. Quelle sono date di pubblicazione, e la maggior parte delle modifiche entra
in vigore dopo (un decreto-legge il giorno successivo, una legge dopo la *vacatio legis*), mentre
la data dell'espressione dentro l'export in diversi casi non è aggiornata. Per questo
`appalti-qa download --refine` confronta il contenuto degli export consecutivi e, dove
differiscono, scarica i giorni intermedi per bisezione finché non conosce il primo giorno di
ogni nuovo testo; si tengono solo questi testi di confine, chiamati con quel giorno. Poi
l'ingestione:

1. **Suddivide ogni testo in unità con chiavi canoniche**: `50/1` (art. 50, comma 1), `225-bis`
   (un articolo senza commi), `all:I.1/2/1` (allegato I.1, art. 2, comma 1), `all:I.3/p3` (il
   terzo blocco numerato di un allegato senza articoli). Un riferimento a una lettera (`50/1/b`)
   corrisponde al suo comma. Gli export fino al 2024 sono testo piatto, quindi commi e lettere
   vengono riconosciuti nel testo con regole di numerazione. Gli export dal 2025 sono
   strutturati. Entrambe le forme producono le stesse chiavi e lo stesso testo. Dove un export
   piatto ricomincia la numerazione dei commi da 1 dentro un articolo (artt. 34, 41 e 62), si
   adotta la numerazione degli export strutturati quando i testi coincidono, così commi come il
   41/13 esistono dal 2023-04-01.
2. **Data ogni versione con la data del suo file**, il primo giorno in cui il testo è stato
   pubblicato. Per esempio, il D.L. 124/2023, pubblicato il 19 settembre 2023, modifica
   l'allegato V.3 dal 20 settembre, e la L. 34/2026, pubblicata il 23 marzo 2026, si applica dal
   7 aprile 2026.
3. **Apre una nuova versione solo quando il testo cambia.** La versione precedente viene chiusa
   (`valid_to` è escluso). La nuova è una *modifica*, attribuita all'ultimo atto modificativo
   presente a quella data nel ciclo di vita dell'export, solo quando le parole cambiate toccano
   il testo che Normattiva segna come modificato (`((...))`, marcatori di soppressione, note di
   abrogazione) oppure il comma è abrogato. Le altre differenze (punteggiatura, una diversa
   divisione in commi, una nota di abrogazione riformulata, parole che un export ha perso o
   duplicato lontano da qualsiasi parte segnata) sono versioni *redazionali*, non attribuite ad
   alcun atto; un difetto dell'export che tocca testo segnato conta comunque come modifica (vedi
   Limiti). Una nuova rubrica da sola non è una nuova versione: la rubrica è salvata con le sue
   date, e quella vigente alla data della domanda viene mostrata, cercata e passata al modello.
   Il corpus ha 2.593 versioni originarie, 589 modificate e 31 redazionali, più 25 righe in cui è
   cambiata solo la rubrica (8 articoli).

Una domanda alla data *D* vede solo le versioni con `valid_from <= D < valid_to`. L'interfaccia
mostra per ogni fonte l'intervallo di vigenza, gli atti che l'hanno modificata e lo storico
completo delle versioni.

```text
60/2 (revisione prezzi)  2023-04-01 → 2024-12-31   testo originario
                         2024-12-31 → (aperto)     D.Lgs. 31 dicembre 2024, n. 209
```

## Valutazione

[`eval/dataset.yaml`](eval/dataset.yaml) contiene 81 domande in italiano scritte come le farebbe
un RUP o un'impresa: 52 con risposta, 12 temporali (coppie della stessa domanda a due date), 8
senza risposta (norme regionali, diritto tributario o penale, importi fissati altrove) e 9 che
richiedono più disposizioni. Ogni domanda ha la sua data, una risposta attesa, i riferimenti
canonici attesi e un estratto letterale. `appalti-qa eval validate --db` verifica che ogni
riferimento esista alla sua data e che ogni estratto compaia nel testo citato. Tutte le 81
domande superano il controllo, e ogni coppia temporale cade su due versioni diverse del testo
datato con esattezza.

> **Tutte le 81 domande sono bozze (`bozza`) in attesa di verifica da parte di un esperto della
> materia.** Un controllo automatico non dimostra che una risposta sia giuridicamente corretta,
> quindi i numeri qui sotto sono indicativi. `eval export-xlsx` e `eval import-xlsx` gestiscono
> il giro di revisione; il file Excel per l'esperto viene scritto in `eval/review/` (non
> committato).

**Ricerca.** Ogni domanda viene cercata alla sua data, sulle 73 domande con riferimenti attesi.
"Per comma" significa che l'unità trovata corrisponde a un riferimento atteso (`50/1/b` è
trovato dall'unità `50/1`); "per articolo" significa che è stato trovato l'articolo giusto. Le
prime tre modalità non usano modelli linguistici; l'ultima è il modo in cui le risposte trovano
le loro fonti (vedi Riordino più sotto).

| Modalità | Recall@1 | Recall@5 | Recall@10 | MRR | Recall@5 per articolo | Recall@10 per articolo | MRR per articolo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lessicale (testo in italiano) | 0.192 | 0.546 | 0.751 | 0.355 | 0.610 | 0.788 | 0.387 |
| Semantica (e5-base) | 0.534 | 0.799 | 0.899 | 0.684 | 0.884 | 0.931 | 0.783 |
| Ibrida (RRF, predefinita per la ricerca) | 0.660 | 0.836 | 0.886 | 0.786 | 0.870 | 0.918 | 0.826 |
| **Riordinata da Claude Haiku 5.5 (predefinita per le risposte)** | 0.847 | 0.977 | 0.977 | 0.957 | 0.993 | 0.993 | 0.970 |

Esecuzione `20261011T212153Z_retrieval` (pubblicata), sul corpus datato con esattezza, con la
numerazione dei commi corretta e le rubriche datate: 73 domande, tutte bozze, k = 1, 3, 5, 10.
Le prime tre righe sono identiche all'esecuzione v1 `20261011T175038Z_retrieval` tranne l'MRR
per articolo della ricerca ibrida (prima 0,827): la correzione della numerazione ha aggiunto i
commi 41/9-41/15 e 62/8-62/18 prima del 2024-12-28 e ha riordinato alcuni candidati più in
basso. La riga riordinata è un'ulteriore esecuzione della configurazione misurata nella
decisione 9 (un'altra, `20261011T205507Z_retrieval`, ha dato MRR 0,946 e recall@5 0,973). Il
report completo, con i risultati per tipo e per argomento, è in
[eval/results/latest_retrieval.md](eval/results/latest_retrieval.md). Con la ricerca ibrida il
71% delle domande ha un comma atteso al primo posto (hit@1) e l'88% tra i primi 5 (hit@5); con
il riordino, il 92% e il 100%. Il gruppo più debole è quello delle domande con più riferimenti
(recall@5 0,556 con la ricerca ibrida, 0,815 con il riordino, su 9 domande). Solo 4 domande
citano esplicitamente un articolo, quindi il riconoscimento dei riferimenti incide poco su
questi numeri.

**Esperimento sulla ricerca: embedding per passaggi** ([decisione 8](docs/decisions.md)).
e5-base è debole sui commi lunghi strutturati a elenco: per "Fino a che importo posso affidare
direttamente un servizio?" il 50/1 (2.135 caratteri, lettere a-e) è al 61° posto per
similarità, e la fusione con quella lista rumorosa lo tiene fuori dai primi 10 della ricerca
ibrida, anche se la ricerca lessicale lo trova al 2°-4° posto. Per questo le unità lunghe sono
indicizzate anche come sotto-passaggi (introduzione, un passaggio per lettera con
l'introduzione, finestre sovrapposte di circa 1.000 caratteri per i blocchi lunghi e le
tabelle), e una versione può prendere il punteggio del suo passaggio migliore. Il metodo è stato
fissato prima di guardare qualsiasi numero: le domande con id dispari formano l'insieme di
sviluppo (37), quelle con id pari l'insieme di test (36); 60 varianti ibride (granularità,
correzione della hubness in stile CSLS, peso lessicale nella RRF, profondità di fusione) sono
state confrontate solo sull'insieme di sviluppo, una regola dichiarata in anticipo ne ha scelta
una, e sarebbe diventata predefinita solo se avesse battuto la base sull'insieme di test (MRR
più alto, recall@5 non più basso).

| Variante | Dev R@5 | Dev MRR | Test R@5 | Test MRR | Tutte 73 R@5 | Tutte 73 MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ibrida, unità intere, RRF semplice (v1, predefinita) | 0.820 | 0.775 | 0.852 | 0.797 | 0.836 | 0.786 |
| Ibrida, passaggi, hubness 0,5, peso lessicale 0,5, profondità 8k (scelta sul dev) | 0.901 | 0.816 | 0.861 | 0.748 | 0.881 | 0.782 |
| Semantica, unità intere | 0.793 | 0.666 | 0.806 | 0.701 | 0.799 | 0.684 |
| Semantica, passaggi | 0.874 | 0.708 | 0.819 | 0.726 | 0.847 | 0.717 |

**La variante scelta non batte la base sull'insieme di test, quindi l'impostazione predefinita
resta invariata.** I passaggi risolvono i casi da cui si era partiti (il 50/1 per la domanda
d'esempio passa da fuori dei primi 10 della ricerca ibrida al 2° posto; la Q021, "Fino a che
importo posso affidare direttamente un lavoro di manutenzione?", da fuori dei primi 10 al 5°
posto) e portano il recall@10 su tutte le 73 domande da 0,886 a 0,927 (recall@5 sulle domande
con più riferimenti da 0,556 a 0,704), ma fanno salire anche altre unità strutturate a elenco, e
sull'insieme di test il comma giusto scende più spesso dal primo al secondo o terzo posto (6
domande peggiorano, 2 migliorano). Con 37 domande l'insieme di sviluppo era troppo piccolo per
scegliere tra 60 varianti senza overfitting. La griglia completa è in
[eval/results/sweeps](eval/results/sweeps), e `appalti-qa eval sweep --all --split dev` (o
`test`) la riproduce.

<p align="center">
  <img src="docs/images/evaluation-retrieval.png" width="720" alt="Pagina della valutazione, ricerca per modalità su 73 domande: lessicale recall@5 54,6% e MRR 0,355, semantica 79,9% e 0,684, ibrida 83,6% e 0,786, ibrida riordinata da un modello 97,7% e 0,957">
</p>

**Riordino** ([decisione 9](docs/decisions.md)). Per le risposte, un insieme più ampio di 40
candidati (liste lessicale, per unità e per passaggi fuse con la RRF) viene riordinato da Claude
Haiku 5.5, che legge ogni candidato e restituisce quelli utili, dal più utile. Una sola
configurazione è stata fissata e committata prima di qualsiasi misura, con la stessa regola di
adozione vista sopra, e misurata in due esecuzioni perché il modello non è deterministico. Regge
in entrambe, quindi il riordino è predefinito per le risposte (`GET /api/v1/search` resta la
semplice ricerca ibrida, che non costa nulla).

| Ricerca | Dev R@5 | Dev MRR | Test R@5 | Test MRR | Tutte 73 R@1 | Tutte 73 R@5 | Tutte 73 MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ibrida (nessun modello) | 0.820 | 0.775 | 0.852 | 0.797 | 0.660 | 0.836 | 0.786 |
| **Riordinata, esecuzione 1** | 0.964 | 0.919 | 0.954 | 0.976 | 0.833 | 0.959 | 0.947 |
| **Riordinata, esecuzione 2** | 0.973 | 0.926 | 0.972 | 0.982 | 0.847 | 0.973 | 0.953 |

20 domande migliorano, 3 passano dal primo al secondo posto, e in un controllo a campione la
domanda d'esempio vista sopra mette il 50/1 al primo posto. Le domande con più riferimenti
restano le più difficili (recall@5 0,556 → 0,778). Ogni chiamata legge circa 16.000 token:
0,0018 $ a domanda a prezzi di listino. L'insieme di test era già stato usato per la
decisione 8, quindi servono domande nuove per confermare l'entità del guadagno. I risultati sono
in [eval/results/rerank](eval/results/rerank).

**Risposte.** Claude Opus 5.5 (effort medium) risponde a tutte le 81 domande con 8 fonti
riordinate; Claude Opus 5.5 valuta anche ogni risposta rispetto a quella attesa con una griglia
in italiano (`correct` 1, `partial` 0,5, `wrong` 0).

| Tipo | n | Correttezza | Precision citazioni | Recall citazioni | Accuratezza astensione |
| --- | ---: | ---: | ---: | ---: | ---: |
| Con risposta | 52 | 0.971 | 0.522 | 1.000 | 1.000 |
| Temporali | 12 | 0.958 | 0.583 | 1.000 | 1.000 |
| Senza risposta | 8 | 1.000 | - | - | 0.625 |
| Più riferimenti | 9 | 0.833 | 0.576 | 0.778 | 1.000 |
| **Tutte** | **81** | **0.957** | **0.538** | **0.973** | **0.963** |

Esecuzione `20261011T205828Z_anthropic_claude-opus-5-5` (pubblicata, tutte le 81 domande, in
bozza). Nessuna risposta è valutata sbagliata; 7 sono parziali, e ciascuna omette una condizione
presente nella risposta attesa (per esempio il limite del 50% alle modifiche contrattuali nella
Q078). Come leggere i numeri:

- *Precision delle citazioni*: una citazione conta come giusta solo se corrisponde a un
  riferimento atteso. Le liste attese contengono il minimo indispensabile, e il modello cita
  anche commi collegati (per la domanda sull'affidamento diretto, il 50/1 e la regola del 62/6
  sui lavori di manutenzione), quindi il valore basso misura più le citazioni in più che quelle
  sbagliate.
- *Astensione*: 3 delle 8 domande senza risposta ricevono una risposta parziale invece di "le
  fonti non consentono di rispondere". Ciascuna dice cosa il Codice non copre (la piattaforma
  regionale, chi firma la determina, la sanzione penale) e cita solo ciò che copre, come chiede
  il prompt; il giudice le valuta tutte e tre corrette, ma non sono astensioni.
- *Autovalutazione*: il giudice è lo stesso modello che risponde, e le risposte attese sono
  bozze, quindi la revisione dell'esperto potrebbe cambiare questi numeri.
- *Latenza* (ricerca, riordino e generazione): mediana 7,8 s, 95° percentile 13,5 s.
- *Costo* a prezzi di listino: 3,09 $ per le risposte compreso il riordino (0,038 $ a
  risposta), 1,01 $ per il giudice.

Le risposte trovano le loro fonti esattamente come fa l'app; le metriche di ricerca
dell'esecuzione vengono da chiamate separate. Senza chiave, il provider finto e un giudice a
sovrapposizione di parole producono solo numeri segnaposto, e `--publish` si rifiuta di
pubblicarli. I costi usano i prezzi di listino; una risposta che l'API ha servito tramite un
modello di riserva è addebitata per ogni tentativo alle tariffe del suo modello, e una risposta
che coinvolge un modello di cui non si conosce il prezzo viene contata a parte invece di
nascondere il totale.

Ogni esecuzione viene scritta in `eval/results/` in JSON e markdown. Viene pubblicata solo
un'esecuzione lanciata con `--publish`: un'esecuzione sulle risposte sostituisce `latest.json`,
quello mostrato nella pagina *Valutazione* dell'app; un'esecuzione sulla ricerca sostituisce
`latest_retrieval.json` e anche `latest.json`, a meno che questo non contenga un'esecuzione
sulle risposte, così un'esecuzione sulla ricerca non nasconde mai i numeri delle risposte già
pubblicati (in quel caso la pagina prende il confronto tra le modalità di ricerca da
`latest_retrieval.json`). La pubblicazione è rifiutata per provider, giudici o embedder finti, e
per esecuzioni semantiche o ibride su un corpus non indicizzato del tutto con il modello
configurato.

## Avvio rapido

Requisiti: Docker. Per lo sviluppo in locale, anche Python 3.12. Servono circa 2 GB di disco per
il modello di embedding e la build CPU di PyTorch.

### Docker Compose

```bash
cp .env.example .env                              # facoltativo; i valori predefiniti funzionano offline
docker compose up -d --build                      # db (127.0.0.1:5433) + app (localhost:8000)
docker compose exec app appalti-qa download --refine  # testi datati con esattezza -> ./data/raw/akn
docker compose exec app appalti-qa ingest         # analisi, versioni, caricamento
docker compose exec app appalti-qa embed          # embedding su CPU (~25-35 min la prima volta)
```

Aprire <http://localhost:8000>.

### Sviluppo in locale

```bash
docker compose up -d db
python3.12 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e ".[dev]"

.venv/bin/appalti-qa download --refine   # richieste educate e in cache; --refine data ogni modifica con esattezza
.venv/bin/appalti-qa ingest
.venv/bin/appalti-qa embed
.venv/bin/appalti-qa serve               # http://127.0.0.1:8000

.venv/bin/appalti-qa eval validate --db
.venv/bin/appalti-qa eval retrieval --all          # lessicale, semantica e ibrida
.venv/bin/appalti-qa eval sweep --all --split dev  # varianti di ricerca sull'insieme di sviluppo
.venv/bin/appalti-qa eval answers --all            # provider finto se non c'è una chiave
# aggiungere --publish per aggiornare eval/results/latest.json (rifiutato con provider, giudici o
# embedder finti, o con un corpus non indicizzato del tutto); retrieval --publish scrive anche latest_retrieval.json

.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/pytest                         # i test sul DB usano un database usa e getta sul server di compose
```

Per rispondere con Claude, impostare `LLM_PROVIDER=anthropic` e `ANTHROPIC_API_KEY` in `.env`.
Per Groq, impostare `LLM_PROVIDER=groq` e `GROQ_API_KEY`. Un provider senza chiave ripiega sul
provider finto, e l'interfaccia lo segnala.

### API JSON

```bash
curl -s localhost:8000/api/v1/answer -H 'Content-Type: application/json' \
  -d '{"question": "Quali sono le soglie di rilevanza europea per i lavori?", "date": "2026-10-11"}'
curl -s 'localhost:8000/api/v1/search?q=revisione%20prezzi&date=2024-06-01&k=5'
curl -s 'localhost:8000/api/v1/units/50/1/b?date=2026-10-11'
```

La documentazione OpenAPI è servita su `/api/docs`.

## Configurazione

Variabili d'ambiente, lette anche da `.env` (vedi [.env.example](.env.example)):

| Variabile | Predefinito | Significato |
| --- | --- | --- |
| `DATABASE_URL` | `postgresql://appalti:appalti@localhost:5433/appalti` | PostgreSQL con pgvector |
| `POSTGRES_PASSWORD` | `appalti` | password del database usata da Docker Compose (solo per lo sviluppo in locale; deve coincidere con `DATABASE_URL`) |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-base` | modello sentence-transformers; `fake` per i test offline |
| `EMBEDDING_DIM` | `768` | deve corrispondere al modello; se cambia, ricreare lo schema e rifare gli embedding |
| `LLM_PROVIDER` | `fake` | `fake`, `anthropic` o `groq` |
| `LLM_MODEL` / `LLM_EFFORT` | `claude-opus-5-5` / `medium` | modello Claude ed effort |
| `LLM_MAX_TOKENS` | `16000` | tetto dell'output (contano anche i token di ragionamento) |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | modello di confronto su Groq |
| `ANTHROPIC_API_KEY`, `GROQ_API_KEY` | vuote | chiavi dei provider |
| `JUDGE_PROVIDER` / `JUDGE_MODEL` | `fake` / `claude-opus-5-5` | giudice della valutazione (`fake` = sovrapposizione di parole) |
| `RETRIEVAL_MODE` | `hybrid` | `lexical`, `semantic` o `hybrid` |
| `DEFAULT_TOP_K` / `RRF_K` | `8` / `60` | fonti per risposta, costante della RRF |
| `FUSION_DEPTH` / `LEXICAL_WEIGHT` | `4` / `1.0` | la ricerca ibrida fonde due liste di `FUSION_DEPTH * k`; peso della lista lessicale nella RRF |
| `SEMANTIC_GRANULARITY` / `HUBNESS_WEIGHT` | `unit` / `0.0` | `passage`: una versione prende il punteggio del suo sotto-passaggio migliore, meno `HUBNESS_WEIGHT` volte il suo punteggio di hub (vedi decisione 8) |
| `RERANK_PROVIDER` / `RERANK_MODEL` | `anthropic` / `claude-haiku-5-5` | le risposte riordinano le fonti con questo modello quando `ANTHROPIC_API_KEY` è impostata (decisione 9); `none` lo disattiva; la sola ricerca non è mai riordinata |
| `RERANK_POOL` / `RERANK_MAX` | `40` / `15` | candidati letti dal riordinatore (liste lessicale, per unità e per passaggi fuse) e quanti può mettere in testa |
| `MIN_RELEVANCE_SCORE` | `0.0` | astensione senza chiamare il modello quando la fonte migliore ha un punteggio inferiore (non ancora calibrata) |
| `MAX_QUESTION_CHARS` | `500` | lunghezza massima della domanda |
| `RATE_LIMIT_PER_IP_PER_HOUR` / `RATE_LIMIT_GLOBAL_PER_DAY` | `20` / `500` | limiti sulle risposte (0 li disattiva) |
| `RATE_LIMIT_SEARCH_PER_IP_PER_HOUR` | `120` | limite per client di `GET /api/v1/search` (0 lo disattiva); `k` è limitato a 20 |
| `CLIENT_HASH_SALT` | casuale per processo | salt per l'hash degli indirizzi dei client nel registro d'uso |
| `FORWARDED_ALLOW_IPS` | vuota | reverse proxy considerati affidabili per `X-Forwarded-For` (`*`: si usa solo l'ultimo hop a destra) |
| `REAL_IP_HEADER` | vuota | header in cui il proxy affidabile più esterno indica il client, letto solo quando tutti gli hop sono affidabili (dietro Cloudflare: `CF-Connecting-IP`) |

## Limiti

- **Non è una consulenza legale.** È uno strumento informativo. Prevalgono il testo ufficiale su
  [Normattiva](https://www.normattiva.it) e la Gazzetta Ufficiale, e le risposte non sostituiscono
  il giudizio di un professionista.
- **Ambito.** Solo il D.Lgs. 36/2023 con i suoi allegati e le sue modifiche. Non copre linee
  guida e delibere ANAC, giurisprudenza, leggi regionali, decreti ministeriali o altri atti a cui
  il Codice rinvia.
- **Granularità.** Una modifica è datata al primo giorno in cui Normattiva la pubblica e
  attribuita per data, non per comma: quando più atti entrano in vigore lo stesso giorno, viene
  attribuita all'ultimo pubblicato (il dubbio viene registrato nel log). Gli allegati senza
  articoli sono divisi in blocchi nell'ordine del documento (`p1`, `p2`, ...), che possono non
  corrispondere alla numerazione a stampa.
- **Modifica o redazionale.** La distinzione si basa sui marcatori di Normattiva: una modifica
  fatta da un atto senza marcatore risulterebbe redazionale, e il testo segnato che differisce
  solo tra gli export piatti del 2024 e quelli strutturati del 2025 conta come modifica (11 unità
  al 2025-03-15 sono attribuite al D.L. 25/2025, diverse delle quali probabilmente di questo
  tipo, ad es. una parola duplicata rimossa accanto a una parte segnata nell'all. I.7, 40/2; vedi
  [docs/modules/ingest.md](docs/modules/ingest.md)). I difetti di un singolo export, come una
  frase dell'art. 125, comma 1, che manca nel testo del 2024-12-31, non vengono corretti.
- **Valutazione.** Le domande sono bozze in attesa della revisione di un esperto, e la qualità
  delle risposte non è ancora stata misurata con un modello reale.
- **L'astensione** dipende dal modello: la soglia di pertinenza che permetterebbe alla sola
  ricerca di rifiutare una domanda non è ancora calibrata.
- **I limiti di frequenza** (sulle risposte e sulla ricerca dell'API JSON) sono tenuti in
  memoria nel processo: si azzerano al riavvio e valgono per singolo worker.

## Fonte dei dati e licenze

Il testo normativo viene da [Normattiva](https://www.normattiva.it), il portale ufficiale della
normativa italiana, in XML Akoma Ntoso 3.0 (OASIS LegalDocML). I testi normativi ufficiali non
sono coperti dal diritto d'autore (art. 5, Legge 22 aprile 1941, n. 633). L'XML grezzo non è
committato: `appalti-qa download` lo scarica in modo educato, una richiesta alla volta, e lo
mette in cache in `data/raw/akn/`. Il testo vigente pubblicato su Normattiva non è la versione
ufficiale: fa fede solo la Gazzetta Ufficiale.

Il codice è rilasciato con licenza MIT, vedi [LICENSE](LICENSE).

## Struttura del progetto

```text
src/appalti_qa/
  config.py, db.py, keys.py, models.py, cli.py   impostazioni, accesso al DB, chiavi canoniche, modelli condivisi, CLI
  ingest/        download da Normattiva, analisi Akoma Ntoso, versioni, caricamento
  retrieval/     embedding, passaggi, ricerca, estrazione dei riferimenti, link a Normattiva
  llm/           provider Anthropic, Groq e finto, prompt
  answer/        orchestrazione delle risposte e astensione
  web/           app FastAPI, template Jinja2, file statici
  evaluation/    dataset, metriche, giudici, report, revisione xlsx, CLI di valutazione
sql/schema.sql   tabelle, vincolo di esclusione sugli intervalli di vigenza, indici GIN e HNSW
eval/            dataset.yaml (domande), README_dataset.md, results/ (sweeps/ per le varianti di ricerca), review/ (file per l'esperto, non committato)
docs/            architettura (contratto tra i moduli), decisioni, note per modulo
tests/           suite pytest per modulo; i test sul DB girano su un database usa e getta
```
